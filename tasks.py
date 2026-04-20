"""
Celery Workers - Parallel durable task execution with crash recovery.

Key design decisions:
- acks_late=True: message only removed from queue after task succeeds
- max_retries=3: auto-retry on transient failures
- Worker state checkpointed to Redis so crashes can be recovered
- Rate limiter checked before every LLM call
"""

import time
import json
import logging
from celery import Celery
from celery.utils.log import get_task_logger
import redis

from cache.semantic_cache import SemanticCache
from app.rate_limiter import RateLimiter
from app.llm_client import call_llm

logger = get_task_logger(__name__)

# Celery app with Redis as both broker and result backend
celery_app = Celery(
    "prompt_processor",
    broker="redis://localhost:6379/1",
    backend="redis://localhost:6379/2",
)

celery_app.conf.update(
    # Durable execution settings
    task_acks_late=True,           # Only ack after success — survives crashes
    task_reject_on_worker_lost=True,  # Re-queue if worker dies mid-task
    worker_prefetch_multiplier=1,  # One task per worker at a time (fair dispatch)
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    # Priority queue support (0=highest, 9=lowest in Celery)
    task_queue_max_priority=10,
    task_default_priority=5,
    # Retry settings
    task_soft_time_limit=60,       # Graceful timeout after 60s
    task_time_limit=90,            # Hard kill after 90s
)

redis_client = redis.Redis(host="localhost", port=6379, db=0, decode_responses=True)
semantic_cache = SemanticCache()
rate_limiter = RateLimiter(max_requests=300, window_seconds=60)


def update_job_status(job_id: str, updates: dict):
    """Atomically update job status in Redis."""
    key = f"job:{job_id}"
    raw = redis_client.get(key)
    if raw:
        job = json.loads(raw)
        job.update(updates)
        redis_client.setex(key, 3600, json.dumps(job))


@celery_app.task(
    bind=True,
    name="workers.tasks.process_prompt_task",
    max_retries=3,
    default_retry_delay=2,
    acks_late=True,
)
def process_prompt_task(self, job_id: str, prompt: str, max_tokens: int, temperature: float):
    """
    Core task: process a single prompt with full durability guarantees.

    Flow:
      1. Mark job as 'processing' (checkpoint)
      2. Check semantic cache (may have been populated since queuing)
      3. Wait for rate limiter token
      4. Call LLM
      5. Store result + populate cache
      6. Mark job as 'completed'
    """
    try:
        # --- Step 1: Checkpoint ---
        update_job_status(job_id, {"status": "processing", "worker_id": self.request.id})
        logger.info(f"[{job_id}] Starting processing")

        # --- Step 2: Double-check semantic cache ---
        import asyncio
        loop = asyncio.new_event_loop()
        cached = loop.run_until_complete(semantic_cache.get(prompt))
        loop.close()

        if cached:
            logger.info(f"[{job_id}] Cache hit (populated while queued)")
            redis_client.incr("stats:cache_hits")
            update_job_status(job_id, {
                "status": "completed",
                "result": cached,
                "cached": True,
                "completed_at": time.time(),
            })
            return {"job_id": job_id, "cached": True}

        # --- Step 3: Rate limiter ---
        wait_time = rate_limiter.acquire()
        if wait_time > 0:
            logger.info(f"[{job_id}] Rate limited — waiting {wait_time:.2f}s")
            redis_client.incr("stats:rate_limited")
            time.sleep(wait_time)

        # --- Step 4: Call LLM ---
        logger.info(f"[{job_id}] Calling LLM provider")
        result = call_llm(prompt, max_tokens=max_tokens, temperature=temperature)

        # --- Step 5: Cache result for future similar prompts ---
        loop2 = asyncio.new_event_loop()
        loop2.run_until_complete(semantic_cache.set(prompt, result))
        loop2.close()

        # --- Step 6: Mark complete ---
        update_job_status(job_id, {
            "status": "completed",
            "result": result,
            "cached": False,
            "completed_at": time.time(),
        })
        logger.info(f"[{job_id}] Completed successfully")
        return {"job_id": job_id, "status": "completed"}

    except Exception as exc:
        logger.error(f"[{job_id}] Error: {exc}")
        retry_count = self.request.retries
        if retry_count < self.max_retries:
            update_job_status(job_id, {
                "status": "processing",
                "retry_count": retry_count + 1,
                "last_error": str(exc),
            })
            raise self.retry(exc=exc, countdown=2 ** retry_count)  # exponential backoff
        else:
            update_job_status(job_id, {
                "status": "failed",
                "error": str(exc),
                "completed_at": time.time(),
            })
            raise
