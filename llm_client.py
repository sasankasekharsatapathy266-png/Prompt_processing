"""
LLM Client - Provider abstraction layer.
Supports OpenAI and Anthropic. Swap via LLM_PROVIDER env variable.
Handles provider-specific rate limit errors with exponential backoff.
"""

import os
import time
import logging
from typing import Optional

logger = logging.getLogger(__name__)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")  # "openai" | "anthropic"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")


def call_llm(prompt: str, max_tokens: int = 512, temperature: float = 0.7) -> str:
    """
    Call the configured LLM provider.
    Retries on 429 (rate limit) with exponential backoff.
    """
    if LLM_PROVIDER == "anthropic":
        return _call_anthropic(prompt, max_tokens, temperature)
    return _call_openai(prompt, max_tokens, temperature)


def _call_openai(prompt: str, max_tokens: int, temperature: float) -> str:
    """OpenAI chat completion."""
    try:
        from openai import OpenAI, RateLimitError
    except ImportError:
        raise ImportError("pip install openai")

    client = OpenAI(api_key=OPENAI_API_KEY)
    for attempt in range(4):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return response.choices[0].message.content
        except RateLimitError:
            wait = 2 ** attempt
            logger.warning(f"OpenAI rate limit hit, waiting {wait}s (attempt {attempt+1})")
            time.sleep(wait)
    raise Exception("OpenAI rate limit exhausted after retries")


def _call_anthropic(prompt: str, max_tokens: int, temperature: float) -> str:
    """Anthropic Messages API."""
    try:
        import anthropic
    except ImportError:
        raise ImportError("pip install anthropic")

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    for attempt in range(4):
        try:
            message = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            return message.content[0].text
        except anthropic.RateLimitError:
            wait = 2 ** attempt
            logger.warning(f"Anthropic rate limit hit, waiting {wait}s (attempt {attempt+1})")
            time.sleep(wait)
    raise Exception("Anthropic rate limit exhausted after retries")
