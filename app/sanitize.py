"""Secret masking, logging filter, and prompt-injection flagging."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

RULES_PATH = Path(__file__).resolve().parent.parent / "config" / "rules.yaml"


@lru_cache(maxsize=1)
def load_rules() -> dict[str, Any]:
    return yaml.safe_load(RULES_PATH.read_text(encoding="utf-8")) or {}


@dataclass
class MaskResult:
    masked_text: str
    was_masked: bool
    matched_types: list[str]


def mask(text: str) -> MaskResult:
    """Mask secrets in code before any LLM call, DB write, or log write."""
    if not text:
        return MaskResult(masked_text="", was_masked=False, matched_types=[])

    rules = load_rules()
    masked = text
    matched_types: list[str] = []

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key and api_key in masked:
        masked = masked.replace(api_key, "[REDACTED_API_KEY]")
        matched_types.append("env_api_key")

    for spec in rules.get("secret_patterns", []):
        pattern = re.compile(spec["pattern"])
        placeholder = spec["placeholder"]
        group_idx = int(spec.get("group", 0))

        def _replace(match: re.Match[str], grp: int = group_idx, ph: str = placeholder) -> str:
            if grp == 0:
                return ph
            start, end = match.span(grp)
            full_start, _ = match.span(0)
            rel_start = start - full_start
            rel_end = end - full_start
            full = match.group(0)
            return full[:rel_start] + ph + full[rel_end:]

        updated, count = pattern.subn(_replace, masked)
        if count > 0:
            masked = updated
            matched_types.append(spec["name"])

    return MaskResult(
        masked_text=masked,
        was_masked=bool(matched_types),
        matched_types=matched_types,
    )


def detect_injection(text: str) -> list[str]:
    """Flag prompt-injection attempts using patterns configured in rules.yaml."""
    if not text:
        return []
    rules = load_rules()
    hits: list[str] = []
    for raw_pat in rules.get("injection_patterns", []):
        if re.search(raw_pat, text):
            hits.append(raw_pat)
    return hits


class MaskingLogFilter(logging.Filter):
    """Ensure log records never emit unmasked secrets."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            record.msg = mask(rendered).masked_text
            record.args = ()
        except Exception:
            record.msg = "[LOG_MASK_ERROR]"
            record.args = ()
        return True
