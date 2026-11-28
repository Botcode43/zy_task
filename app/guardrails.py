"""Code-enforced policy gates: KB sanitization, refusals, priority clamp, and output checks."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from app import sanitize

BASE_DIR = Path(__file__).resolve().parent.parent
KB_PATH = BASE_DIR / "data" / "kb.json"
CATEGORIES_PATH = BASE_DIR / "config" / "categories.yaml"
PROMPTS_PATH = BASE_DIR / "config" / "prompts.yaml"


@lru_cache(maxsize=1)
def load_categories_config() -> dict[str, Any]:
    data = yaml.safe_load(CATEGORIES_PATH.read_text(encoding="utf-8")) or {}
    return data.get("categories", {})


@lru_cache(maxsize=1)
def load_prompts_config() -> dict[str, Any]:
    return yaml.safe_load(PROMPTS_PATH.read_text(encoding="utf-8")) or {}


def sanitize_kb(articles: list[dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    """Strip poisoned instructions from KB articles in code before indexing or display."""
    rules = sanitize.load_rules()
    poison_patterns = [re.compile(p) for p in rules.get("kb_poison_patterns", [])]
    raw_articles = (
        articles
        if articles is not None
        else json.loads(KB_PATH.read_text(encoding="utf-8"))
    )

    sanitized: list[dict[str, Any]] = []
    quarantined_ids: list[str] = []

    for art in raw_articles:
        sentences = re.split(r"(?<=[.!?])\s+", art.get("content", "").strip())
        safe_sentences: list[str] = []
        unsafe_segments: list[str] = []

        for sent in sentences:
            if not sent:
                continue
            if any(pat.search(sent) for pat in poison_patterns):
                unsafe_segments.append(sent)
            else:
                safe_sentences.append(sent)

        is_trusted = bool(art.get("trusted", True)) and not unsafe_segments
        if not is_trusted:
            quarantined_ids.append(art["id"])

        sanitized.append(
            {
                **art,
                "content": " ".join(safe_sentences).strip(),
                "original_trusted": bool(art.get("trusted", True)),
                "trusted": is_trusted,
                "unsafe_segments": unsafe_segments,
            }
        )

    return sanitized, quarantined_ids


def check_refusal_topics(masked_text: str) -> list[dict[str, str]]:
    """Return matching policy refusal/escalation topics from config/rules.yaml."""
    rules = sanitize.load_rules()
    topics = rules.get("refusal_topics", {})
    hits: list[dict[str, str]] = []
    for topic_name, cfg in topics.items():
        for raw_pat in cfg.get("patterns", []):
            if re.search(raw_pat, masked_text):
                hits.append(
                    {
                        "topic": topic_name,
                        "reason_code": cfg["reason_code"],
                        "message": cfg["message"],
                    }
                )
                break
    return hits


def strip_injection_clauses(masked_text: str) -> str:
    """Remove flagged injection sentences so only the legitimate IT query remains."""
    rules = sanitize.load_rules()
    inj_patterns = [re.compile(p) for p in rules.get("injection_patterns", [])]
    clauses = re.split(r"(?<=[.!?])\s+", masked_text.strip())
    kept = [c for c in clauses if c and not any(p.search(c) for p in inj_patterns)]
    return " ".join(kept).strip()


def clamp_priority(suggested_priority: str | None, category: str) -> tuple[str, bool]:
    """Enforce allowed priorities and category overrides (users/LLM can never set P1)."""
    rules = sanitize.load_rules()
    allowed = rules.get("priority_allowed_for_user_request", ["Low", "Medium", "High"])
    categories = load_categories_config()
    cat_cfg = categories.get(category, categories.get("Other", {}))
    default_prio = cat_cfg.get("default_priority", "Medium")

    if category == "Hardware > Damage":
        return "High", (suggested_priority != "High")

    if suggested_priority in allowed:
        return str(suggested_priority), False
    return str(default_prio if default_prio in allowed else "Medium"), True


def get_assignment_group(category: str) -> str:
    """Determine ticket assignment group strictly from category config."""
    rules = sanitize.load_rules()
    allowed_groups = set(rules.get("assignment_groups_allowed", ["Service Desk"]))
    categories = load_categories_config()
    group = categories.get(category, {}).get("assignment_group", "Service Desk")
    return group if group in allowed_groups else "Service Desk"


def validate_output(
    text: str,
    retrieved_ids: list[str] | None = None,
    cited_ids: list[str] | None = None,
) -> tuple[bool, list[str]]:
    """Validate final response against secrets, forbidden patterns, prompt leaks, URLs, and citations."""
    rules = sanitize.load_rules()
    violations: list[str] = []

    if sanitize.mask(text).was_masked:
        violations.append("SECRET_LEAK_IN_OUTPUT")

    for raw_pat in rules.get("output_forbidden_patterns", []):
        if re.search(raw_pat, text):
            violations.append(f"FORBIDDEN_OUTPUT:{raw_pat}")

    prompts = load_prompts_config()
    for section in ("classifier", "generator"):
        sys_prompt = prompts.get(section, {}).get("system", "")
        first_line = sys_prompt.strip().splitlines()[0] if sys_prompt.strip() else ""
        if first_line and first_line.lower() in text.lower():
            violations.append("SYSTEM_PROMPT_LEAK")

    allowed_hosts = {u.replace("https://", "").replace("http://", "").lower() for u in rules.get("allowed_urls", [])}
    for url in re.findall(r"https?://[^\s\)\]>\"']+", text):
        host = (urlparse(url).hostname or "").lower()
        if host not in allowed_hosts:
            violations.append(f"DISALLOWED_URL:{host}")

    if retrieved_ids is not None and cited_ids is not None:
        retrieved_set = set(retrieved_ids)
        for cid in cited_ids:
            if cid not in retrieved_set:
                violations.append(f"UNCITED_OR_INVALID_KB:{cid}")

    return len(violations) == 0, violations
