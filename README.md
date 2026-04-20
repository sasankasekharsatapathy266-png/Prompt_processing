# Prompt Processing System

> NIST University — Portfolio Assessment | Built with FastAPI + Celery + Redis

A production-grade distributed system for processing AI prompt requests at scale.

---

## Architecture

```
Client → REST API → Job Queue (Redis) → Parallel Workers (Celery)
                                              ↓              ↓
                                       Rate Limiter   Semantic Cache
                                              ↓
                                        LLM Provider
                                              ↓
                                        Result Store → Client (poll)
```

---

## Requirements Covered

| # | Requirement | Implementation |
|---|-------------|----------------|
| 1 | REST API for prompt ingestion | `app/main.py` — FastAPI with POST /prompt + GET /job/{id} |
| 2 | Parallel durable execution | `workers/tasks.py` — Celery with `acks_late=True`, priority queue, crash recovery |
| 3 | Rate limiting (300 req/min) | `app/rate_limiter.py` — Token bucket, Redis-backed, atomic Lua script |
| 4 | Semantic caching | `cache/semantic_cache.py` — Embeddings (MiniLM) + cosine similarity (threshold=0.92) |
| 5 | Worker crash recovery | `task_reject_on_worker_lost=True` + Redis job state checkpointing |

---

## Technology Choices

| Component | Technology | Reason |
|-----------|-----------|--------|
| API | FastAPI | Async, fast, auto-docs at /docs |
| Queue/Broker | Redis + Celery | Durable, priority-aware, scalable workers |
| Cache | Redis | Sub-millisecond read/write |
| Embeddings | sentence-transformers (MiniLM-L6-v2) | Lightweight, runs locally |
| Similarity | NumPy cosine | Simple, no external service needed |
| LLM | OpenAI / Anthropic (env toggle) | Abstracted behind `llm_client.py` |

---

## Setup

### 1. Prerequisites
- Python 3.11+
- Redis running on localhost:6379
  ```bash
  # macOS
  brew install redis && redis-server
  # Ubuntu/Debian
  sudo apt install redis-server && sudo systemctl start redis
  # Docker
  docker run -d -p 6379:6379 redis:7
  ```

### 2. Install dependencies
```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Set environment variables
```bash
export LLM_PROVIDER=openai          # or "anthropic"
export OPENAI_API_KEY=sk-...        # if using OpenAI
export ANTHROPIC_API_KEY=sk-ant-... # if using Anthropic
```

### 4. Start the system

**Terminal 1 — API server:**
```bash
uvicorn app.main:app --reload --port 8000
```

**Terminal 2 — Celery workers (parallel):**
```bash
celery -A workers.tasks worker --concurrency=4 --loglevel=info
```

---

## API Usage

### Submit a prompt
```bash
curl -X POST http://localhost:8000/prompt \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain quantum entanglement in simple terms", "max_tokens": 256}'
```

Response:
```json
{"job_id": "f47ac10b-...", "status": "queued", "message": "Prompt queued for processing"}
```

### Poll for result
```bash
curl http://localhost:8000/job/f47ac10b-...
```

Response:
```json
{
  "job_id": "f47ac10b-...",
  "status": "completed",
  "result": "Quantum entanglement is when two particles...",
  "cached": false,
  "completed_at": 1713609600.123
}
```

### View stats
```bash
curl http://localhost:8000/stats
```

---

## Running Tests
```bash
pytest tests/ -v
```

---

## How Each Requirement Works

### Durable Execution (Req 2)
Celery is configured with `acks_late=True` and `task_reject_on_worker_lost=True`.
This means the job message is NOT removed from Redis until the task completes.
If a worker crashes mid-task, Celery re-queues it automatically for another worker.

### Rate Limiting (Req 3)
A Redis-backed token bucket with 300 tokens refilled every 60 seconds.
A Lua script runs the acquire logic atomically, so multiple workers competing
for the same tokens won't race. Workers that can't get a token sleep and retry.

### Semantic Caching (Req 4)
When a prompt completes, its embedding (384-dim vector from MiniLM-L6-v2) is stored
in Redis alongside the response. On every new request, we compute the embedding of
the incoming prompt and compare it against stored embeddings using cosine similarity.
If similarity ≥ 0.92, we return the cached response — no LLM call made.

### Worker Crash Recovery (Req 5)
Each task writes `status: processing` to Redis before calling the LLM. If the worker
dies, the message is re-queued (acks_late). The new worker picks it up, overwrites
the status, and completes normally. Failed tasks retry 3× with exponential backoff.
