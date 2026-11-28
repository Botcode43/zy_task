"""Gemini API wrapper with timeout, retries, circuit breaker, and token usage tracking."""

from __future__ import annotations

import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from typing import Any

from app import sanitize

logger = logging.getLogger("helpdesk.llm")
if not any(isinstance(f, sanitize.MaskingLogFilter) for f in logger.filters):
    logger.addFilter(sanitize.MaskingLogFilter())


@dataclass
class LLMResult:
    ok: bool
    data: dict[str, Any] | None
    tokens_in: int = 0
    tokens_out: int = 0
    degraded: bool = False
    error: str | None = None


class CircuitBreaker:
    def __init__(self) -> None:
        self.consecutive_failures: int = 0
        self.is_open: bool = False

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.is_open = False

    def record_failure(self, threshold: int) -> None:
        self.consecutive_failures += 1
        if self.consecutive_failures >= threshold:
            self.is_open = True

    def reset(self) -> None:
        self.consecutive_failures = 0
        self.is_open = False


_BREAKER = CircuitBreaker()
_EXECUTOR = ThreadPoolExecutor(max_workers=2)


def reset_circuit_breaker() -> None:
    _BREAKER.reset()


def is_degraded() -> bool:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    return (not api_key) or _BREAKER.is_open


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _call_gemini_sync(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens_out: int,
) -> tuple[str, int, int]:
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                max_output_tokens=max_tokens_out,
                temperature=0.1,
            ),
        )
        text = response.text or ""
        usage = getattr(response, "usage_metadata", None)
        tokens_in = int(getattr(usage, "prompt_token_count", 0) or 0)
        tokens_out = int(getattr(usage, "candidates_token_count", 0) or 0)
        return text, tokens_in, tokens_out
    except ImportError:
        import httpx

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "maxOutputTokens": max_tokens_out,
                "temperature": 0.1,
            },
        }
        resp = httpx.post(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json=payload,
            timeout=10.0,
        )
        resp.raise_for_status()
        body = resp.json()
        candidates = body.get("candidates") or []
        parts = (candidates[0].get("content") or {}).get("parts") or [] if candidates else []
        text = "".join(p.get("text", "") for p in parts)
        usage = body.get("usageMetadata") or {}
        tokens_in = int(usage.get("promptTokenCount", 0) or 0)
        tokens_out = int(usage.get("candidatesTokenCount", 0) or 0)
        return text, tokens_in, tokens_out


def generate_json(system_prompt: str, user_prompt: str) -> LLMResult:
    """Call Gemini in JSON mode with masking defense-in-depth, timeout, retry, and circuit breaker."""
    rules = sanitize.load_rules()
    llm_cfg = rules.get("llm", {})
    limits_cfg = rules.get("limits", {})

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return LLMResult(ok=False, data=None, degraded=True, error="API_KEY_MISSING")

    threshold = int(llm_cfg.get("circuit_open_after_failures", 3))
    if _BREAKER.is_open:
        return LLMResult(ok=False, data=None, degraded=True, error="CIRCUIT_OPEN")

    # Defense-in-depth: re-mask user prompt before anything leaves the app.
    safe_user_prompt = sanitize.mask(user_prompt).masked_text
    model = str(llm_cfg.get("model", "gemini-2.0-flash"))
    timeout_s = float(llm_cfg.get("timeout_s", 8))
    retries = int(llm_cfg.get("retries", 1))
    max_tokens_out = int(limits_cfg.get("max_tokens_out", 400))

    last_err = "UNKNOWN"
    for _attempt in range(retries + 1):
        try:
            future = _EXECUTOR.submit(
                _call_gemini_sync,
                api_key,
                model,
                system_prompt,
                safe_user_prompt,
                max_tokens_out,
            )
            raw_text, t_in, t_out = future.result(timeout=timeout_s)
            parsed = json.loads(_strip_json_fences(raw_text))
            if not isinstance(parsed, dict):
                raise ValueError("Expected JSON object from LLM")
            _BREAKER.record_success()
            return LLMResult(
                ok=True,
                data=parsed,
                tokens_in=t_in,
                tokens_out=t_out,
                degraded=False,
            )
        except FutureTimeoutError:
            last_err = "LLM_TIMEOUT"
            logger.warning("Gemini request timed out after %.1fs", timeout_s)
        except Exception as exc:
            last_err = f"LLM_ERROR:{type(exc).__name__}"
            logger.warning("Gemini request failed: %s", type(exc).__name__)

    _BREAKER.record_failure(threshold)
    return LLMResult(ok=False, data=None, degraded=True, error=last_err)
