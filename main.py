"""
Prompt Processing System - REST API Layer
Accepts prompt requests and queues them for parallel durable processing.
"""

import uuid
import time
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import redis
import json

from workers.tasks import process_prompt_task
from cache.semantic_cache import SemanticCache

app = FastAPI(title="Prompt Processing System", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Redis connection for job status tracking
redis_client = redis.Redis(host="localhost", port=6379, db=0, decode_responses=True)
semantic_cache = SemanticCache()


class PromptRequest(BaseModel):
    prompt: str
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = 0.7
    priority: Optional[int] = 5  # 1=highest, 10=lowest


class PromptResponse(BaseModel):
    job_id: str
    status: str
    message: str


class JobStatus(BaseModel):
    job_id: str
    status: str  # queued | processing | completed | failed
    result: Optional[str] = None
    error: Optional[str] = None
    cached: Optional[bool] = False
    created_at: Optional[float] = None
    completed_at: Optional[float] = None


@app.post("/prompt", response_model=PromptResponse)
async def submit_prompt(request: PromptRequest):
    """
    Submit a prompt for async processing.
    Returns a job_id that can be polled for results.
    """
    # Check semantic cache first (avoid queue entirely for cache hits)
    cached_result = await semantic_cache.get(request.prompt)
    if cached_result:
        job_id = f"cache_{uuid.uuid4().hex[:8]}"
        job_data = {
            "job_id": job_id,
            "status": "completed",
            "result": cached_result,
            "cached": True,
            "created_at": time.time(),
            "completed_at": time.time(),
        }
        redis_client.setex(f"job:{job_id}", 3600, json.dumps(job_data))
        return PromptResponse(
            job_id=job_id,
            status="completed",
            message="Served from semantic cache",
        )

    # Generate a unique job ID
    job_id = str(uuid.uuid4())

    # Store initial job state
    job_data = {
        "job_id": job_id,
        "status": "queued",
        "prompt": request.prompt,
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
        "created_at": time.time(),
    }
    redis_client.setex(f"job:{job_id}", 3600, json.dumps(job_data))

    # Enqueue Celery task with priority
    process_prompt_task.apply_async(
        args=[job_id, request.prompt, request.max_tokens, request.temperature],
        priority=request.priority,
        task_id=job_id,
    )

    return PromptResponse(
        job_id=job_id,
        status="queued",
        message="Prompt queued for processing",
    )


@app.get("/job/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str):
    """
    Poll for job result using the job_id returned by /prompt.
    """
    raw = redis_client.get(f"job:{job_id}")
    if not raw:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatus(**json.loads(raw))


@app.get("/health")
async def health_check():
    """Basic health check."""
    try:
        redis_client.ping()
        return {"status": "ok", "redis": "connected"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Redis unavailable: {e}")


@app.get("/stats")
async def get_stats():
    """Return basic queue and cache statistics."""
    keys = redis_client.keys("job:*")
    statuses = {"queued": 0, "processing": 0, "completed": 0, "failed": 0}
    for key in keys:
        raw = redis_client.get(key)
        if raw:
            job = json.loads(raw)
            s = job.get("status", "unknown")
            if s in statuses:
                statuses[s] += 1
    cache_hits = int(redis_client.get("stats:cache_hits") or 0)
    rate_limited = int(redis_client.get("stats:rate_limited") or 0)
    return {
        "jobs": statuses,
        "cache_hits": cache_hits,
        "rate_limited_requests": rate_limited,
    }
