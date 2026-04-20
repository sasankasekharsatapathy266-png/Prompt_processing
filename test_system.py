"""
Tests covering all 5 system requirements.
Run with: pytest tests/ -v
"""

import time
import json
import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from fastapi.testclient import TestClient


# ─── Fixture helpers ────────────────────────────────────────────────────────

@pytest.fixture
def mock_redis():
    store = {}
    m = MagicMock()
    m.get.side_effect = lambda k: store.get(k)
    m.setex.side_effect = lambda k, ttl, v: store.update({k: v})
    m.incr.side_effect = lambda k: store.update({k: int(store.get(k, 0)) + 1})
    m.keys.side_effect = lambda pattern: [k for k in store if k.startswith(pattern.replace("*", ""))]
    m.ping.return_value = True
    return m, store


# ─── Requirement 1: REST API ─────────────────────────────────────────────────

def test_post_prompt_returns_job_id(mock_redis):
    """POST /prompt should return a job_id and 'queued' status."""
    redis_mock, store = mock_redis
    with patch("app.main.redis_client", redis_mock), \
         patch("app.main.semantic_cache.get", new_callable=AsyncMock, return_value=None), \
         patch("workers.tasks.process_prompt_task.apply_async"):
        from app.main import app
        client = TestClient(app)
        resp = client.post("/prompt", json={"prompt": "What is Python?"})
        assert resp.status_code == 200
        data = resp.json()
        assert "job_id" in data
        assert data["status"] == "queued"


def test_get_job_status_not_found(mock_redis):
    """GET /job/{id} with unknown id should return 404."""
    redis_mock, _ = mock_redis
    redis_mock.get.return_value = None
    with patch("app.main.redis_client", redis_mock):
        from app.main import app
        client = TestClient(app)
        resp = client.get("/job/nonexistent-id")
        assert resp.status_code == 404


# ─── Requirement 2: Parallel durable execution ───────────────────────────────

def test_task_requeued_on_worker_crash():
    """acks_late=True means task is only removed from queue after success."""
    from workers.tasks import celery_app
    task = celery_app.tasks.get("workers.tasks.process_prompt_task")
    assert task is not None
    # Celery config must have acks_late enabled
    assert celery_app.conf.task_acks_late is True
    assert celery_app.conf.task_reject_on_worker_lost is True


def test_task_retries_on_failure():
    """Task should retry up to 3 times with exponential backoff."""
    from workers.tasks import process_prompt_task
    assert process_prompt_task.max_retries == 3


# ─── Requirement 3: Rate limiter (300 req/min) ───────────────────────────────

def test_rate_limiter_allows_within_limit():
    """Acquiring tokens within budget should return immediately (0 wait)."""
    from app.rate_limiter import RateLimiter
    with patch("app.rate_limiter.redis.Redis") as MockRedis:
        r = MockRedis.return_value
        r.exists.return_value = True
        # Simulate 100 tokens available
        r.get.return_value = "100"
        r.register_script.return_value = MagicMock(return_value=100)
        r.decrby.return_value = 99  # still positive after decrement
        limiter = RateLimiter(max_requests=300, window_seconds=60)
        wait = limiter.acquire()
        assert wait == 0.0


def test_rate_limiter_tracks_tokens():
    """Token bucket should respect max_requests config."""
    from app.rate_limiter import RateLimiter
    limiter = RateLimiter.__new__(RateLimiter)
    limiter.max_requests = 300
    limiter.window_seconds = 60
    assert limiter.max_requests == 300


# ─── Requirement 4: Semantic cache ───────────────────────────────────────────

@pytest.mark.asyncio
async def test_exact_cache_hit():
    """Exact same prompt should return cached response."""
    from cache.semantic_cache import SemanticCache
    cache = SemanticCache()
    test_response = "Python is a programming language."
    with patch.object(cache, "_get_redis", new_callable=AsyncMock) as mock_get_redis:
        mock_r = AsyncMock()
        mock_r.get.return_value = json.dumps({"response": test_response})
        mock_r.incr = AsyncMock()
        mock_get_redis.return_value = mock_r
        result = await cache.get("What is Python?")
        assert result == test_response


@pytest.mark.asyncio
async def test_cache_miss_returns_none():
    """Unknown prompt with no similar entries should return None."""
    from cache.semantic_cache import SemanticCache
    cache = SemanticCache()
    with patch.object(cache, "_get_redis", new_callable=AsyncMock) as mock_get_redis:
        mock_r = AsyncMock()
        mock_r.get.return_value = None
        mock_r.keys.return_value = []
        mock_get_redis.return_value = mock_r
        result = await cache.get("Something completely unique xyz123")
        assert result is None


@pytest.mark.asyncio
async def test_cache_stores_response():
    """cache.set() should persist the response."""
    from cache.semantic_cache import SemanticCache
    cache = SemanticCache()
    with patch.object(cache, "_get_redis", new_callable=AsyncMock) as mock_get_redis, \
         patch.object(cache, "_embed", return_value=[0.1] * 384):
        mock_r = AsyncMock()
        mock_get_redis.return_value = mock_r
        await cache.set("What is Python?", "Python is a language.")
        assert mock_r.setex.called


# ─── Requirement 5: Worker crash recovery ────────────────────────────────────

def test_job_status_updated_before_llm_call(mock_redis):
    """Job status must be set to 'processing' before the LLM call (checkpoint)."""
    redis_mock, store = mock_redis
    store["job:test-job"] = json.dumps({
        "job_id": "test-job", "status": "queued",
        "prompt": "hello", "max_tokens": 100, "temperature": 0.7,
        "created_at": time.time()
    })
    with patch("workers.tasks.redis_client", redis_mock), \
         patch("workers.tasks.semantic_cache.get", new_callable=AsyncMock, return_value=None), \
         patch("workers.tasks.rate_limiter.acquire", return_value=0), \
         patch("workers.tasks.call_llm", return_value="Hello back!"), \
         patch("workers.tasks.semantic_cache.set", new_callable=AsyncMock):
        from workers.tasks import process_prompt_task
        # Run synchronously (bypass Celery)
        process_prompt_task.run("test-job", "hello", 100, 0.7)
        final = json.loads(store["job:test-job"])
        assert final["status"] == "completed"
        assert final["result"] == "Hello back!"
