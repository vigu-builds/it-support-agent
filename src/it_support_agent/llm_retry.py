"""Retry wrapper for LLM calls: backs off on rate limits (429) and temporary outages (5xx).

Free API tiers (e.g. Gemini free tier: a few requests per minute) regularly return 429/503.
Instead of failing the user's turn, we wait (honouring the server's "retry in Ns" hint) and retry.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Callable

logger = logging.getLogger("it_support_agent.llm_retry")

_TRANSIENT = re.compile(r"\b(429|500|502|503|504)\b|RESOURCE_EXHAUSTED|UNAVAILABLE|rate.?limit|overloaded|"
                        r"high demand|timed? ?out|temporarily", re.IGNORECASE)
_RETRY_HINT = re.compile(r"retry in (\d+(?:\.\d+)?)s|retryDelay'?:\s*'(\d+)s", re.IGNORECASE)


def is_transient(exc: Exception) -> bool:
    return bool(_TRANSIENT.search(f"{type(exc).__name__} {exc}"))


def is_rate_limit(exc: Exception) -> bool:
    return bool(re.search(r"429|RESOURCE_EXHAUSTED|rate.?limit|quota", f"{type(exc).__name__} {exc}", re.IGNORECASE))


def _wait_seconds(exc: Exception, attempt: int, max_wait: float) -> float:
    match = _RETRY_HINT.search(str(exc))
    hinted = float(next(g for g in match.groups() if g)) + 1 if match else 0.0
    return min(max(hinted, 2.0 * 2 ** attempt), max_wait)


def invoke_with_retry(call: Callable[[], Any], max_retries: int, max_wait: float) -> Any:
    """Run ``call``; on a transient error wait and retry up to ``max_retries`` times, then re-raise."""
    for attempt in range(max_retries + 1):
        try:
            return call()
        except Exception as exc:  # provider SDKs raise many different exception types
            if attempt >= max_retries or not is_transient(exc):
                raise
            wait = _wait_seconds(exc, attempt, max_wait)
            logger.warning("LLM call failed (%s); retry %d/%d in %.0fs",
                           str(exc).splitlines()[0][:120], attempt + 1, max_retries, wait)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def friendly_llm_error(exc: Exception) -> str:
    """Short, user-facing explanation; the full error stays in the log."""
    if is_rate_limit(exc):
        return ("the AI service's rate limit was reached (free-tier quota). "
                "Please wait about a minute and try again")
    if is_transient(exc):
        return "the AI service is temporarily busy. Please try again in a moment"
    return f"the AI model could not be reached ({type(exc).__name__})"
