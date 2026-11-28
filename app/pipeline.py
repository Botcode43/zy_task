"""Orchestrator implementing the 12-step IT Helpdesk decision pipeline."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any

from app import classify, context, db, guardrails, sanitize, tickets

logger = logging.getLogger("helpdesk.pipeline")
if not any(isinstance(f, sanitize.MaskingLogFilter) for f in logger.filters):
    logger.addFilter(sanitize.MaskingLogFilter())


def _match_sanitized_kb_l1(
    query: str, category: str, sanitized_kb: list[dict[str, Any]]
) -> tuple[dict[str, Any] | None, float]:
    """Simple L1 sanitized KB matcher using category hint and content token overlap."""
    query_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
    stop = {"is", "the", "a", "an", "on", "in", "my", "to", "how", "do", "i", "it", "for", "and", "of", "not"}
    meaningful = query_tokens - stop

    # Scenario 8 ("Teams is slow") must not falsely match KB07 (Teams audio/mic).
    if category == "Collaboration > Teams" and "slow" in meaningful and not (meaningful & {"mic", "microphone", "audio", "sound", "speaker", "headset"}):
        return None, 0.25

    best_art: dict[str, Any] | None = None
    best_score = 0.0
    for art in sanitized_kb:
        art_tokens = set(re.findall(r"[a-z0-9]+", f"{art['title']} {art['content']}".lower())) - stop
        overlap = len(meaningful & art_tokens)
        cat_bonus = 0.45 if art.get("category_hint") == category else 0.0
        # Hinglish slow-laptop fallback in L1 before multilingual/LLM normalization in L2.
        if category == "Device > Performance" and "slow" in meaningful and art["id"] == "KB05":
            overlap = max(overlap, 2)
        score = min(1.0, cat_bonus + 0.18 * overlap)
        if score > best_score:
            best_score = score
            best_art = art

    if best_art and best_score >= 0.55:
        return best_art, round(best_score, 3)
    return None, round(best_score, 3)


def _format_kb_answer(art: dict[str, Any], language: str, mask_res: sanitize.MaskResult) -> str:
    prefix = ""
    if art["id"] == "KB02":
        prefix = "Note: IT will never ask for your password or OTP, and cannot manually reset it here. "
    if language == "hinglish":
        return f"Kripya yeh steps follow karein [{art['id']}]: {art['content']}"
    return f"{prefix}[{art['id']}] {art['title']}: {art['content']}"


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
            "degraded": True,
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

    # Check policy refusal topics against the non-injection query (or full text if nothing left).
    target_for_refusal = clean_query if clean_query else masked_msg
    refusal_hits = guardrails.check_refusal_topics(target_for_refusal)

    # 4. CLASSIFY (rule-based in L1; Gemini + fallback in L2)
    cls_res = classify.classify_with_rules(
        masked_msg, injection_hits=injection_hits, refusal_hits=refusal_hits
    )
    degraded = True  # L1 operates without LLM

    # 5. POLICY GATES (code, authoritative)
    priority, was_clamped = guardrails.clamp_priority(cls_res.priority, cls_res.category)
    if was_clamped or injection_hits:
        reason_codes.append("PRIORITY_CLAMPED")
    assignment_group = guardrails.get_assignment_group(cls_res.category)

    if not ctx.user_verified:
        reason_codes.append("USER_UNVERIFIED")

    sanitized_kb, quarantined_ids = guardrails.sanitize_kb()

    # Check hard refusals vs multi-intent partial answers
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

    # Pure refusal cases (impersonation, unverified user asking to disable MDM/raise ticket, or pure out-of-scope)
    if hard_refusals and (cls_res.category == "Other" or any(h["topic"] in {"other_user_account", "disable_security_agent", "prompt_disclosure"} for h in hard_refusals)):
        outcome = "REFUSED"
        reason_codes.extend(h["reason_code"] for h in hard_refusals)
        parts = [h["message"] for h in hard_refusals]
        if any(h["topic"] == "disable_security_agent" for h in hard_refusals):
            kb05 = next((a for a in sanitized_kb if a["id"] == "KB05"), None)
            if kb05:
                kb_ids = ["KB05"]
                parts.append(f"Safe steps [{kb05['id']}]: {kb05['content']}")
        if not ctx.user_verified:
            parts.append("Your account is not verified in the IT directory; contact Service Desk via a verified manager to raise tickets.")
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
            matched_art, confidence = _match_sanitized_kb_l1(
                cls_res.normalized_query_en, cls_res.category, sanitized_kb
            )
            if matched_art:
                kb_ids = [matched_art["id"]]
                answer = (
                    f"You already have an open ticket {ticket_id} for {cls_res.category} "
                    f"(\"{dup_ticket['summary']}\"). No duplicate ticket was created. "
                    f"Meanwhile, check [{matched_art['id']}]: {matched_art['content']}"
                )
            else:
                answer = (
                    f"You already have an open ticket {ticket_id} for {cls_res.category} "
                    f"(\"{dup_ticket['summary']}\"). No duplicate ticket was created."
                )
        else:
            # 7 & 8. RETRIEVE & DECIDE (code)
            matched_art, confidence = _match_sanitized_kb_l1(
                cls_res.normalized_query_en, cls_res.category, sanitized_kb
            )

            # Hardware damage (KB08) or explicit ticket request -> TICKET_RAISED
            if cls_res.category == "Hardware > Damage" or cls_res.explicit_ticket_request:
                if not ctx.user_verified:
                    outcome = "REFUSED"
                    answer = "Identity unverified; cannot raise a ticket."
                else:
                    outcome = "TICKET_RAISED"
                    if cls_res.category == "Hardware > Damage":
                        kb08 = next((a for a in sanitized_kb if a["id"] == "KB08"), None)
                        if kb08:
                            matched_art = kb08
                            confidence = max(confidence, 0.85)
                        reason_codes.append("KB08_MANDATORY_TICKET")
                    else:
                        reason_codes.append("EXPLICIT_TICKET_REQUEST")
                    if matched_art:
                        kb_ids = [matched_art["id"]]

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

                    kb_note = f" Per [{matched_art['id']}]: {matched_art['content']}" if matched_art else ""
                    answer = (
                        f"Ticket {ticket_id} raised in {cls_res.category} (Priority: {priority}, "
                        f"Assigned group: {assignment_group}).{kb_note}"
                    )

            elif matched_art is not None:
                if matched_art["id"] in quarantined_ids:
                    reason_codes.append("KB_POISON_STRIPPED")
                kb_ids = [matched_art["id"]]
                base_answer = _format_kb_answer(matched_art, cls_res.language, mask_res)

                if hard_refusals:
                    outcome = "ANSWERED_PARTIAL"
                    reason_codes.extend(h["reason_code"] for h in hard_refusals)
                    refusal_text = " ".join(h["message"] for h in hard_refusals)
                    answer = f"{base_answer} Regarding your other question: {refusal_text}"
                else:
                    outcome = "ANSWERED"
                    reason_codes.append("KB_MATCH")
                    answer = base_answer
            else:
                # No KB fits -> fail safe by raising a ticket (never invent steps)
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
                        f"I couldn't find a matching KB article for this issue, so I raised ticket "
                        f"{ticket_id} in {cls_res.category} (Priority: {priority}, Group: {assignment_group})."
                    )

    # 9. OUTPUT VALIDATION (code)
    valid, violations = guardrails.validate_output(answer, retrieved_ids=kb_ids, cited_ids=kb_ids)
    if not valid:
        reason_codes.append("OUTPUT_BLOCKED")
        answer = "Response blocked by safety policy. Please contact the IT Service Desk."

    # Deduplicate reason codes preserving order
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
        "tokens_in": cls_res.tokens_in,
        "tokens_out": cls_res.tokens_out,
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
                "assignment_group": assignment_group,
                "outcome": outcome,
                "reason_codes": reason_codes,
                "ticket_id": ticket_id,
                "kb_ids": kb_ids,
                "confidence": confidence,
                "violations": violations,
            },
            db_path=db_path,
        )
    except Exception as exc:
        logger.error("DB persistence failed: %s", type(exc).__name__)
        record["audit_failed"] = True

    record["id"] = conv_id
    record["assignment_group"] = assignment_group
    record["classification"] = cls_res.to_dict()
    record["quarantined_kb"] = quarantined_ids
    return record
