"""
Semantic Cache
Stores LLM responses and retrieves them for semantically similar prompts —
not just exact string matches. This avoids redundant LLM calls for prompts
that mean the same thing expressed differently.

Example:
  "What is Python?" and "Can you explain Python programming language?" 
  will hit the same cache entry if cosine similarity > threshold.

Tech stack choices:
  - Redis: fast storage for cached responses
  - sentence-transformers (all-MiniLM-L6-v2): lightweight embedding model
  - numpy: cosine similarity computation
  - Threshold: 0.92 (tunable — lower = more aggressive caching)
"""

import json
import hashlib
import asyncio
import logging
import numpy as np
import redis.asyncio as aioredis

logger = logging.getLogger(__name__)

SIMILARITY_THRESHOLD = 0.92
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Fast, 384-dim, runs locally
CACHE_TTL = 86400  # 24 hours


def _cosine_similarity(a: list, b: list) -> float:
    a, b = np.array(a), np.array(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


class SemanticCache:
    def __init__(self):
        self._redis = None
        self._model = None
        self._lock = asyncio.Lock()

    async def _get_redis(self):
        if self._redis is None:
            self._redis = await aioredis.from_url("redis://localhost:6379/3")
        return self._redis

    def _get_model(self):
        """Lazy-load the embedding model (avoids startup cost if cache disabled)."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(EMBEDDING_MODEL)
                logger.info(f"Loaded embedding model: {EMBEDDING_MODEL}")
            except ImportError:
                logger.warning(
                    "sentence-transformers not installed. "
                    "Semantic cache falling back to exact-match only."
                )
        return self._model

    def _embed(self, text: str) -> list:
        """Generate embedding vector for a text."""
        model = self._get_model()
        if model is None:
            return []
        return model.encode(text, normalize_embeddings=True).tolist()

    def _exact_key(self, prompt: str) -> str:
        return f"scache:exact:{hashlib.sha256(prompt.encode()).hexdigest()}"

    async def get(self, prompt: str) -> str | None:
        """
        Look up a cached response for this prompt.
        1. Try exact hash match (fastest)
        2. Scan embeddings for semantic similarity match
        """
        r = await self._get_redis()

        # 1. Exact match
        exact_key = self._exact_key(prompt)
        exact = await r.get(exact_key)
        if exact:
            await r.incr("stats:cache_hits")
            return json.loads(exact)["response"]

        # 2. Semantic match
        embedding = self._embed(prompt)
        if not embedding:
            return None  # Model unavailable, skip semantic search

        keys = await r.keys("scache:embed:*")
        for key in keys:
            raw = await r.get(key)
            if not raw:
                continue
            entry = json.loads(raw)
            similarity = _cosine_similarity(embedding, entry["embedding"])
            if similarity >= SIMILARITY_THRESHOLD:
                logger.info(f"Semantic cache hit (similarity={similarity:.3f})")
                await r.incr("stats:cache_hits")
                return entry["response"]

        return None

    async def set(self, prompt: str, response: str):
        """
        Store a prompt-response pair in the cache.
        Saves both the exact hash entry and the embedding entry.
        """
        r = await self._get_redis()
        embedding = self._embed(prompt)

        # Store exact-match entry
        exact_key = self._exact_key(prompt)
        await r.setex(exact_key, CACHE_TTL, json.dumps({"response": response}))

        # Store embedding entry for semantic search
        if embedding:
            import uuid
            embed_key = f"scache:embed:{uuid.uuid4().hex}"
            await r.setex(
                embed_key,
                CACHE_TTL,
                json.dumps({
                    "prompt": prompt,
                    "response": response,
                    "embedding": embedding,
                }),
            )
        logger.info(f"Cached response for prompt (len={len(prompt)})")
