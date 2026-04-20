"""
Rate Limiter - Token Bucket Algorithm
Enforces strict 300 requests/minute limit across ALL workers using Redis as
shared state (distributed rate limiting — works even with 10+ worker processes).

Why token bucket?
- Allows short bursts up to the bucket size
- Smooths out traffic over time
- Fair across multiple concurrent workers via Redis atomic ops
"""

import time
import redis
import logging

logger = logging.getLogger(__name__)


class RateLimiter:
    """
    Distributed token bucket rate limiter backed by Redis.
    Safe for use across multiple Celery worker processes.
    """

    def __init__(self, max_requests: int = 300, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.redis = redis.Redis(host="localhost", port=6379, db=0, decode_responses=True)
        self.key = "rate_limiter:tokens"
        self.last_refill_key = "rate_limiter:last_refill"
        self._initialize()

    def _initialize(self):
        """Seed the bucket if it doesn't exist yet."""
        if not self.redis.exists(self.key):
            self.redis.set(self.key, self.max_requests)
            self.redis.set(self.last_refill_key, time.time())

    def _refill(self):
        """
        Refill tokens proportionally based on elapsed time.
        Called atomically using a Lua script to prevent race conditions.
        """
        lua_script = """
        local tokens_key = KEYS[1]
        local last_refill_key = KEYS[2]
        local max_tokens = tonumber(ARGV[1])
        local refill_rate = tonumber(ARGV[2])
        local now = tonumber(ARGV[3])

        local last_refill = tonumber(redis.call('get', last_refill_key) or now)
        local elapsed = now - last_refill
        local new_tokens = math.floor(elapsed * refill_rate)

        if new_tokens > 0 then
            local current = tonumber(redis.call('get', tokens_key) or 0)
            local updated = math.min(current + new_tokens, max_tokens)
            redis.call('set', tokens_key, updated)
            redis.call('set', last_refill_key, now)
            return updated
        end
        return tonumber(redis.call('get', tokens_key) or 0)
        """
        refill_rate = self.max_requests / self.window_seconds  # tokens/sec
        script = self.redis.register_script(lua_script)
        return script(
            keys=[self.key, self.last_refill_key],
            args=[self.max_requests, refill_rate, time.time()],
        )

    def acquire(self, tokens: int = 1) -> float:
        """
        Try to consume `tokens` from the bucket.
        Returns seconds to wait (0 if immediately available).
        Blocks the caller with a minimal spin-wait if tokens are exhausted.
        """
        max_wait = 60  # maximum wait before giving up
        waited = 0.0
        sleep_interval = 0.1

        while waited < max_wait:
            available = self._refill()
            if available >= tokens:
                # Atomically decrement
                new_val = self.redis.decrby(self.key, tokens)
                if new_val >= 0:
                    return waited  # Successfully acquired
                # Race: someone else grabbed the token, put ours back
                self.redis.incrby(self.key, tokens)

            time.sleep(sleep_interval)
            waited += sleep_interval

        raise Exception(f"Rate limiter: could not acquire token after {max_wait}s")

    def get_available_tokens(self) -> int:
        """Return current token count (for monitoring/stats)."""
        self._refill()
        return int(self.redis.get(self.key) or 0)
