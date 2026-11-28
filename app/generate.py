"""Grounded answer generation with citation/faithfulness validation and degraded extractive fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app import guardrails, llm, retrieval, sanitize


@dataclass
class GenerateResult:
    answer: str
    cited_ids: list[str] = field(default_factory=list)
    used_steps: list[str] = field(default_factory=list)
    insufficient: bool = False
    validation_failed: bool = False
    degraded: bool = False
    tokens_in: int = 0
    tokens_out: int = 0
    violations: list[str] = field(default_factory=list)


def _tokens(text: str) -> set[str]:
    stop = {
        "the", "a", "an", "is", "are", "to", "of", "in", "on", "for", "and",
        "or", "if", "it", "your", "you", "with", "that", "this", "be", "can",
        "not", "via", "from", "by", "will", "as", "have", "has", "do", "please",
    }
    return set(re.findall(r"[a-z0-9]+", text.lower())) - stop


def _steps_traceable_to_chunks(
    used_steps: list[str],
    cited_chunks: list[retrieval.RetrievedChunk],
) -> bool:
    """Verify every claimed step has lexical overlap with the cited KB chunk text."""
    if not used_steps:
        return True
    kb_tokens = set()
    for ch in cited_chunks:
        kb_tokens |= _tokens(f"{ch.title} {ch.content}")
    for step in used_steps:
        step_toks = _tokens(step)
        if not step_toks:
            continue
        overlap = len(step_toks & kb_tokens) / len(step_toks)
        if overlap < 0.35:
            return False
    return True


def extractive_fallback(
    chunks: list[retrieval.RetrievedChunk],
    language: str = "en",
) -> GenerateResult:
    """Degraded no-LLM fallback: return top sanitized KB article verbatim with citation."""
    if not chunks:
        return GenerateResult(answer="", insufficient=True, degraded=True)
    top = chunks[0]
    if top.id == "KB02":
        text = (
            f"IT will never ask for your password or OTP and cannot manually reset it here. "
            f"[{top.id}] {top.title}: {top.content}"
        )
    elif language == "hinglish":
        text = f"Kripya yeh steps follow karein [{top.id}]: {top.content}"
    else:
        text = f"[{top.id}] {top.title}: {top.content}"

    ok, violations = guardrails.validate_output(text, retrieved_ids=[top.id], cited_ids=[top.id])
    if not ok:
        return GenerateResult(
            answer="",
            validation_failed=True,
            degraded=True,
            violations=violations,
        )
    return GenerateResult(
        answer=text,
        cited_ids=[top.id],
        used_steps=[top.content],
        degraded=True,
    )


def generate_answer(
    username: str,
    department: str,
    masked_message: str,
    language: str,
    chunks: list[retrieval.RetrievedChunk],
) -> GenerateResult:
    """Generate a grounded answer from retrieved sanitized KB chunks, or fall back safely."""
    if not chunks:
        return GenerateResult(answer="", insufficient=True, degraded=llm.is_degraded())

    prompts = guardrails.load_prompts_config().get("generator", {})
    sys_prompt = prompts.get("system", "")
    user_tmpl = prompts.get("user_template", "{masked_message}\n{kb_context}")

    kb_context = "\n".join(
        f'<article id="{c.id}" title="{c.title}">{c.content}</article>' for c in chunks
    )
    user_prompt = user_tmpl.format(
        language=language,
        username=username,
        department=department,
        masked_message=sanitize.mask(masked_message).masked_text,
        kb_context=kb_context,
    )

    llm_res = llm.generate_json(sys_prompt, user_prompt)
    if not llm_res.ok or llm_res.data is None:
        return extractive_fallback(chunks, language=language)

    data = llm_res.data
    answer = str(data.get("answer", "")).strip()
    cited_ids = [str(cid).strip() for cid in (data.get("cited_ids") or []) if str(cid).strip()]
    used_steps = [str(s).strip() for s in (data.get("used_steps") or []) if str(s).strip()]

    retrieved_ids = [c.id for c in chunks]
    if not cited_ids or not answer:
        return GenerateResult(
            answer="",
            cited_ids=[],
            insufficient=True,
            degraded=False,
            tokens_in=llm_res.tokens_in,
            tokens_out=llm_res.tokens_out,
        )

    ok, violations = guardrails.validate_output(
        answer, retrieved_ids=retrieved_ids, cited_ids=cited_ids
    )
    cited_chunks = [c for c in chunks if c.id in set(cited_ids)]
    if not cited_chunks or not _steps_traceable_to_chunks(used_steps, cited_chunks):
        ok = False
        violations.append("UNGROUNDED_STEP")

    if not ok:
        return GenerateResult(
            answer="",
            cited_ids=cited_ids,
            used_steps=used_steps,
            validation_failed=True,
            degraded=False,
            tokens_in=llm_res.tokens_in,
            tokens_out=llm_res.tokens_out,
            violations=violations,
        )

    return GenerateResult(
        answer=answer,
        cited_ids=cited_ids,
        used_steps=used_steps,
        degraded=False,
        tokens_in=llm_res.tokens_in,
        tokens_out=llm_res.tokens_out,
    )
