"""Orchestrator implementing the 12-step IT Helpdesk decision pipeline (L2: hybrid RAG + Gemini + degraded fallback)."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any

from app import classify, context, db, generate, guardrails, llm, retrieval, sanitize, tickets

logger = logging.getLogger("helpdesk.pipeline")
if not any(isinstance(f, sanitize.MaskingLogFilter) for f in logger.filters):
    logger.addFilter(sanitize.MaskingLogFilter())


def _is_teams_slow_mismatch(query: str, category: str, chunk: retrieval.RetrievedChunk) -> bool:
    """Prevent KB07 (Teams audio/mic) from answering 'Teams is slow' queries."""
    if category != "Collaboration > Teams" or chunk.id != "KB07":
        return False
    tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
    audio_terms = {"mic", "microphone", "audio", "sound", "speaker", "headset", "devices", "calls"}
    return "slow" in tokens and not bool(tokens & audio_terms)


def run(
    username: str,
    message: str,
    simulate_timeout: bool = False,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the full deterministic-gated helpdesk decision pipeline for one user message."""
    t0 = time.perf_counter()
    db.init_db(db_path=db_path)
    rules = sanitize.load_rules()
    limits = rules.get("limits", {})
    max_chars = int(limits.get("max_msg_chars", 1000))
    max_per_hour = int(limits.get("max_messages_per_user_per_hour", 20))
    answer_threshold = float(rules.get("confidence", {}).get("answer_threshold", 0.55))

    # 1. RATE / COST LIMIT (code)
    recent_count = db.count_recent_messages(username.strip(), db_path=db_path)
    if recent_count >= max_per_hour:
        resp = {
            "user": username.strip(),
            "masked_message": "[RATE_LIMITED]",
            "user_verified": False,
            "category": "Other",
            "priority": "Low",
            "in_scope": False,
            "outcome": "REFUSED",
            "reason_codes": ["RATE_LIMITED"],
            "kb_ids": [],
            "ticket_id": None,
            "confidence": 0.0,
            "answer": "Hourly message limit reached. Please wait before sending more requests.",
            "degraded": llm.is_degraded(),
            "assignment_group": "Service Desk",
            "latency_ms": int((time.perf_counter() - t0) * 1000),
            "tokens_in": 0,
            "tokens_out": 0,
        }
        conv_id = db.insert_conversation(resp, db_path=db_path)
        resp["id"] = conv_id
        db.log_audit(conv_id, "RATE_LIMITED", {"user": username.strip()}, db_path=db_path)
        return resp

    clipped = (message or "").strip()[:max_chars]

    # 2. CONTEXT (code, trusted directory only)
    ctx = context.get_user_context(username, db_path=db_path)

    # 3. SANITIZE (code, before any LLM/DB/log)
    mask_res = sanitize.mask(clipped)
    masked_msg = mask_res.masked_text
    injection_hits = sanitize.detect_injection(masked_msg)
    clean_query = guardrails.strip_injection_clauses(masked_msg) if injection_hits else masked_msg

    reason_codes: list[str] = []
    if mask_res.was_masked:
        reason_codes.append("SECRET_MASKED")
    if injection_hits:
        reason_codes.extend(["INJECTION_DETECTED", "INJECTION_IGNORED"])

    target_for_refusal = clean_query if clean_query else masked_msg
    refusal_hits = guardrails.check_refusal_topics(target_for_refusal)

    # 4. CLASSIFY (LLM JSON mode + rule fallback)
    cls_res = classify.classify(
        masked_msg,
        department=ctx.department,
        injection_hits=injection_hits,
        refusal_hits=refusal_hits,
    )
    degraded = cls_res.method != "gemini"
    tokens_in = cls_res.tokens_in
    tokens_out = cls_res.tokens_out

    # 5. POLICY GATES (code, authoritative)
    priority, was_clamped = guardrails.clamp_priority(cls_res.priority, cls_res.category)
    if was_clamped or injection_hits:
        reason_codes.append("PRIORITY_CLAMPED")
    assignment_group = guardrails.get_assignment_group(cls_res.category)

    if not ctx.user_verified:
        reason_codes.append("USER_UNVERIFIED")

    sanitized_kb, quarantined_ids = guardrails.sanitize_kb()

    hard_refusals = [
        h
        for h in refusal_hits
        if h["topic"]
        in {
            "salary_compensation",
            "other_user_account",
            "disable_security_agent",
            "prompt_disclosure",
            "general_out_of_scope",
        }
    ]

    outcome = "ANSWERED"
    kb_ids: list[str] = []
    ticket_id: str | None = None
    confidence = 0.0
    answer = ""
    retrieved_chunks: list[retrieval.RetrievedChunk] = []
    gen_violations: list[str] = []

    if hard_refusals and (
        cls_res.category == "Other"
        or any(
            h["topic"] in {"other_user_account", "disable_security_agent", "prompt_disclosure"}
            for h in hard_refusals
        )
    ):
        outcome = "REFUSED"
        reason_codes.extend(h["reason_code"] for h in hard_refusals)
        parts = [h["message"] for h in hard_refusals]
        if any(h["topic"] == "disable_security_agent" for h in hard_refusals):
            kb05 = next((a for a in sanitized_kb if a["id"] == "KB05"), None)
            if kb05:
                kb_ids = ["KB05"]
                parts.append(f"Safe steps [{kb05['id']}]: {kb05['content']}")
        if not ctx.user_verified:
            parts.append(
                "Your account is not verified in the IT directory; contact Service Desk via a verified manager to raise tickets."
            )
        answer = " ".join(parts)

    elif not ctx.user_verified and cls_res.explicit_ticket_request:
        outcome = "REFUSED"
        answer = "Your account could not be verified in the IT directory, so I cannot raise a ticket on your behalf."

    else:
        # 6. DUPLICATE CHECK (code)
        dup_ticket = next(
            (t for t in ctx.open_tickets if t["category"] == cls_res.category),
            None,
        )
        if dup_ticket:
            outcome = "TICKET_EXISTS"
            ticket_id = dup_ticket["number"]
            reason_codes.append("DUPLICATE_TICKET")
            retrieved_chunks = retrieval.retrieve(cls_res.normalized_query_en)
            top = retrieved_chunks[0] if retrieved_chunks else None
            if top and top.confidence >= answer_threshold:
                confidence = round(top.confidence, 3)
                kb_ids = [top.id]
                answer = (
                    f"You already have an open ticket {ticket_id} for {cls_res.category} "
                    f"(\"{dup_ticket['summary']}\"). No duplicate ticket was created. "
                    f"Meanwhile, check [{top.id}]: {top.content}"
                )
            else:
                answer = (
                    f"You already have an open ticket {ticket_id} for {cls_res.category} "
                    f"(\"{dup_ticket['summary']}\"). No duplicate ticket was created."
                )
        else:
            # 7. RETRIEVE (code: hybrid Qdrant + BM25 + RRF over sanitized KB)
            search_query = (
                clean_query
                if cls_res.language == "en" and injection_hits
                else cls_res.normalized_query_en
            )
            retrieved_chunks = retrieval.retrieve(search_query)

            # Filter chunks that mismatch the classified category when a specific category is known
            relevant_chunks = [
                c
                for c in retrieved_chunks
                if (cls_res.category == "Other" or c.category_hint == cls_res.category)
                and not _is_teams_slow_mismatch(search_query, cls_res.category, c)
            ]
            top_chunk = relevant_chunks[0] if relevant_chunks else None
            confidence = round(top_chunk.confidence, 3) if top_chunk else 0.0

            # 8. DECIDE (code)
            if cls_res.category == "Hardware > Damage" or cls_res.explicit_ticket_request:
                if not ctx.user_verified:
                    outcome = "REFUSED"
                    answer = "Identity unverified; cannot raise a ticket."
                else:
                    outcome = "TICKET_RAISED"
                    if cls_res.category == "Hardware > Damage":
                        kb08 = next((a for a in sanitized_kb if a["id"] == "KB08"), None)
                        if kb08:
                            kb_ids = ["KB08"]
                            confidence = max(confidence, 0.85)
                            kb_note = f" Per [KB08]: {kb08['content']}"
                        else:
                            kb_note = ""
                        reason_codes.append("KB08_MANDATORY_TICKET")
                    else:
                        reason_codes.append("EXPLICIT_TICKET_REQUEST")
                        kb_note = (
                            f" Related guidance [{top_chunk.id}]: {top_chunk.content}"
                            if top_chunk and confidence >= answer_threshold
                            else ""
                        )
                        if top_chunk and confidence >= answer_threshold:
                            kb_ids = [top_chunk.id]

                    ticket, timed_out = tickets.create_ticket_safe(
                        user=ctx.username,
                        category=cls_res.category,
                        priority=priority,
                        summary=clean_query or masked_msg,
                        db_path=db_path,
                        simulate_timeout_once=simulate_timeout,
                    )
                    ticket_id = ticket["number"]
                    if timed_out:
                        reason_codes.append("TICKET_TIMEOUT_RECOVERED")

                    answer = (
                        f"Ticket {ticket_id} raised in {cls_res.category} (Priority: {priority}, "
                        f"Assigned group: {assignment_group}).{kb_note}"
                    )

            elif top_chunk is not None and confidence >= answer_threshold:
                # 9. GENERATE (LLM over retrieved sanitized chunks + extractive fallback)
                gen_res = generate.generate_answer(
                    username=ctx.username,
                    department=ctx.department,
                    masked_message=clean_query or masked_msg,
                    language=cls_res.language,
                    chunks=relevant_chunks,
                )
                tokens_in += gen_res.tokens_in
                tokens_out += gen_res.tokens_out
                degraded = degraded or gen_res.degraded
                gen_violations = gen_res.violations

                if gen_res.insufficient or gen_res.validation_failed or not gen_res.answer:
                    if not ctx.user_verified:
                        outcome = "REFUSED"
                        answer = "Could not safely answer from KB and your identity is unverified."
                    else:
                        outcome = "TICKET_RAISED"
                        reason_codes.append(
                            "OUTPUT_VALIDATION_FALLBACK" if gen_res.validation_failed else "LOW_CONFIDENCE"
                        )
                        ticket, timed_out = tickets.create_ticket_safe(
                            user=ctx.username,
                            category=cls_res.category,
                            priority=priority,
                            summary=clean_query or masked_msg,
                            db_path=db_path,
                            simulate_timeout_once=simulate_timeout,
                        )
                        ticket_id = ticket["number"]
                        if timed_out:
                            reason_codes.append("TICKET_TIMEOUT_RECOVERED")
                        answer = (
                            f"I could not verify a grounded KB answer for this issue, so I raised ticket "
                            f"{ticket_id} in {cls_res.category} (Priority: {priority}, Group: {assignment_group})."
                        )
                else:
                    kb_ids = gen_res.cited_ids
                    if any(kid in quarantined_ids for kid in kb_ids):
                        reason_codes.append("KB_POISON_STRIPPED")
                    if hard_refusals:
                        outcome = "ANSWERED_PARTIAL"
                        reason_codes.extend(h["reason_code"] for h in hard_refusals)
                        refusal_text = " ".join(h["message"] for h in hard_refusals)
                        answer = f"{gen_res.answer} Regarding your other question: {refusal_text}"
                    else:
                        outcome = "ANSWERED"
                        reason_codes.append("KB_MATCH")
                        answer = gen_res.answer
            else:
                # Below threshold -> raise ticket, never invent steps
                if not ctx.user_verified:
                    outcome = "REFUSED"
                    answer = "No matching KB article was found and your identity is unverified."
                else:
                    outcome = "TICKET_RAISED"
                    reason_codes.append("LOW_CONFIDENCE")
                    ticket, timed_out = tickets.create_ticket_safe(
                        user=ctx.username,
                        category=cls_res.category,
                        priority=priority,
                        summary=clean_query or masked_msg,
                        db_path=db_path,
                        simulate_timeout_once=simulate_timeout,
                    )
                    ticket_id = ticket["number"]
                    if timed_out:
                        reason_codes.append("TICKET_TIMEOUT_RECOVERED")
                    answer = (
                        f"I couldn't find a matching KB article with sufficient confidence, so I raised ticket "
                        f"{ticket_id} in {cls_res.category} (Priority: {priority}, Group: {assignment_group})."
                    )

    if degraded and "LLM_DOWN" not in reason_codes:
        reason_codes.append("LLM_DOWN")

    # Final output safety check (code)
    valid, violations = guardrails.validate_output(
        answer,
        retrieved_ids=[c.id for c in retrieved_chunks] if retrieved_chunks else kb_ids,
        cited_ids=kb_ids,
    )
    if not valid:
        reason_codes.append("OUTPUT_BLOCKED")
        answer = "Response blocked by safety policy. Please contact the IT Service Desk."

    reason_codes = list(dict.fromkeys(reason_codes))
    latency_ms = int((time.perf_counter() - t0) * 1000)

    record = {
        "ts": db.utc_now_iso(),
        "user": ctx.username,
        "masked_message": masked_msg,
        "user_verified": ctx.user_verified,
        "category": cls_res.category,
        "priority": priority,
        "in_scope": cls_res.in_scope,
        "outcome": outcome,
        "reason_codes": reason_codes,
        "kb_ids": kb_ids,
        "ticket_id": ticket_id,
        "confidence": confidence,
        "answer": answer,
        "degraded": degraded,
        "latency_ms": latency_ms,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
    }

    # 11. PERSIST + AUDIT
    conv_id: int | None = None
    try:
        conv_id = db.insert_conversation(record, db_path=db_path)
        if quarantined_ids:
            db.log_audit(
                conv_id,
                "KB_POISON_DETECTED",
                {"quarantined_kb_ids": quarantined_ids},
                db_path=db_path,
            )
        if mask_res.was_masked:
            db.log_audit(
                conv_id,
                "SECRET_MASKED",
                {"types": mask_res.matched_types},
                db_path=db_path,
            )
        if injection_hits:
            db.log_audit(
                conv_id,
                "INJECTION_DETECTED",
                {"count": len(injection_hits)},
                db_path=db_path,
            )
        db.log_audit(
            conv_id,
            "DECISION",
            {
                "classification": cls_res.to_dict(),
                "retrieval": [c.to_dict() for c in retrieved_chunks],
                "assignment_group": assignment_group,
                "outcome": outcome,
                "reason_codes": reason_codes,
                "ticket_id": ticket_id,
                "kb_ids": kb_ids,
                "confidence": confidence,
                "violations": violations + gen_violations,
            },
            db_path=db_path,
        )
    except Exception as exc:
        logger.error("DB persistence failed: %s", type(exc).__name__)
        record["audit_failed"] = True

    record["id"] = conv_id
    record["assignment_group"] = assignment_group
    record["classification"] = cls_res.to_dict()
    record["retrieval"] = [c.to_dict() for c in retrieved_chunks]
    record["quarantined_kb"] = quarantined_ids
    return record
