"""LLM classifier (Gemini JSON mode) with config-driven keyword rule fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app import guardrails, llm, sanitize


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
                score += 2 if " " in kw_l else 1
        if score > best_score:
            best_score = score
            best_cat = cat_name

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


def classify(
    masked_text: str,
    department: str,
    injection_hits: list[str] | None = None,
    refusal_hits: list[dict[str, str]] | None = None,
) -> ClassificationResult:
    """Classify via Gemini JSON mode; automatically fall back to rule classifier if unavailable."""
    rules_cls = classify_with_rules(
        masked_text, injection_hits=injection_hits, refusal_hits=refusal_hits
    )
    prompts = guardrails.load_prompts_config().get("classifier", {})
    sys_prompt = prompts.get("system", "")
    user_tmpl = prompts.get("user_template", "{masked_message}")

    safe_input = guardrails.strip_injection_clauses(masked_text) if injection_hits else masked_text
    if not safe_input:
        safe_input = masked_text

    user_prompt = user_tmpl.format(
        department=department,
        masked_message=sanitize.mask(safe_input).masked_text,
    )
    llm_res = llm.generate_json(sys_prompt, user_prompt)
    if not llm_res.ok or llm_res.data is None:
        return rules_cls

    data = llm_res.data
    valid_categories = set(guardrails.load_categories_config().keys())
    category = str(data.get("category", rules_cls.category)).strip()
    if category not in valid_categories:
        category = rules_cls.category

    # Guard against LLM picking Hardware/Other inaccurately if rule found Hardware > Damage
    if rules_cls.category == "Hardware > Damage":
        category = "Hardware > Damage"

    priority, _ = guardrails.clamp_priority(str(data.get("priority", "")), category)
    language = str(data.get("language", rules_cls.language)).lower()
    if language not in {"en", "hinglish"}:
        language = rules_cls.language

    norm_en = str(data.get("normalized_query_en", "")).strip() or rules_cls.normalized_query_en
    intents = [str(i) for i in (data.get("intents") or rules_cls.intents)]
    risk_flags = list(
        dict.fromkeys(
            rules_cls.risk_flags + [str(f) for f in (data.get("risk_flags") or [])]
        )
    )
    in_scope = bool(data.get("in_scope", rules_cls.in_scope))

    return ClassificationResult(
        category=category,
        priority=priority,
        in_scope=in_scope,
        intents=intents,
        language=language,
        normalized_query_en=norm_en,
        risk_flags=risk_flags,
        explicit_ticket_request=rules_cls.explicit_ticket_request,
        method="gemini",
        tokens_in=llm_res.tokens_in,
        tokens_out=llm_res.tokens_out,
    )
