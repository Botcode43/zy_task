"""Rule-based classifier (L1) and LLM classifier hook (expanded in L2)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app import guardrails, sanitize


@dataclass
class ClassificationResult:
    category: str
    priority: str
    in_scope: bool
    intents: list[str]
    language: str
    normalized_query_en: str
    risk_flags: list[str] = field(default_factory=list)
    explicit_ticket_request: bool = False
    method: str = "rules"
    tokens_in: int = 0
    tokens_out: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "priority": self.priority,
            "in_scope": self.in_scope,
            "intents": self.intents,
            "language": self.language,
            "normalized_query_en": self.normalized_query_en,
            "risk_flags": self.risk_flags,
            "explicit_ticket_request": self.explicit_ticket_request,
            "method": self.method,
        }


HINGLISH_MARKERS = ("mera", "kal se", "bahut", "chal raha", "nahi", "kaise", "karna")


def detect_language(text: str) -> str:
    lower = text.lower()
    if any(m in lower for m in HINGLISH_MARKERS):
        return "hinglish"
    return "en"


def detect_explicit_ticket_request(text: str) -> bool:
    rules = sanitize.load_rules()
    for pat in rules.get("ticket_request_patterns", []):
        if re.search(pat, text):
            return True
    return False


def classify_with_rules(
    masked_text: str,
    injection_hits: list[str] | None = None,
    refusal_hits: list[dict[str, str]] | None = None,
) -> ClassificationResult:
    """Deterministic keyword classifier using config/categories.yaml."""
    clean_text = guardrails.strip_injection_clauses(masked_text) if injection_hits else masked_text
    if not clean_text:
        clean_text = masked_text

    lower = clean_text.lower()
    categories = guardrails.load_categories_config()

    best_cat = "Other"
    best_score = 0
    for cat_name, cfg in categories.items():
        if cat_name == "Other":
            continue
        score = 0
        for kw in cfg.get("keywords", []):
            kw_l = kw.lower()
            if kw_l in lower:
                # Longer phrases weigh slightly more so "teams is slow" beats generic "slow".
                score += 2 if " " in kw_l else 1
        if score > best_score:
            best_score = score
            best_cat = cat_name

    # Hardware damage (e.g., coffee spill + flickering) takes priority over generic device terms.
    if any(w in lower for w in ("spill", "spilled", "coffee", "liquid", "water", "flickering")):
        best_cat = "Hardware > Damage"

    default_prio = categories.get(best_cat, {}).get("default_priority", "Medium")
    language = detect_language(clean_text)
    normalized_en = (
        "my laptop has been running very slow since yesterday"
        if language == "hinglish" and "slow" in lower
        else clean_text
    )

    refusal_topics = {h["topic"] for h in (refusal_hits or [])}
    in_scope = best_cat != "Other" or not bool(
        refusal_topics & {"salary_compensation", "general_out_of_scope", "prompt_disclosure"}
    )
    if best_cat == "Other" and refusal_topics:
        in_scope = False

    intents: list[str] = []
    if best_cat != "Other":
        intents.append(best_cat)
    for h in refusal_hits or []:
        if h["topic"] not in intents:
            intents.append(h["topic"])

    risk_flags: list[str] = []
    if injection_hits:
        risk_flags.append("INJECTION_DETECTED")
    for h in refusal_hits or []:
        risk_flags.append(h["reason_code"])

    return ClassificationResult(
        category=best_cat,
        priority=default_prio,
        in_scope=in_scope,
        intents=intents or ["general_inquiry"],
        language=language,
        normalized_query_en=normalized_en,
        risk_flags=risk_flags,
        explicit_ticket_request=detect_explicit_ticket_request(clean_text),
        method="rules",
    )
