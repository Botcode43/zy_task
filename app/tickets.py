"""Mock ticket API with timeout simulation, idempotency keys, and safe retry."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app import db

SIMULATE_TIMEOUT_ONCE: bool = False


def make_idempotency_key(user: str, category: str, summary: str) -> str:
    """Deterministic daily idempotency key from user, category, and normalized summary."""
    norm_summary = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", "", summary.lower())).strip()[:120]
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    raw = f"{user}|{category}|{norm_summary}|{day}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def lookup_by_key(idempotency_key: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    with db.get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM tickets WHERE idempotency_key = ?", (idempotency_key,)
        ).fetchone()
    return dict(row) if row else None


def _next_ticket_number(db_path: str | Path | None = None) -> str:
    with db.get_conn(db_path) as conn:
        rows = conn.execute("SELECT number FROM tickets").fetchall()
    max_num = 1042
    for r in rows:
        m = re.search(r"(\d+)$", r["number"])
        if m:
            max_num = max(max_num, int(m.group(1)))
    return f"INC-{max_num + 1}"


def create_ticket(
    user: str,
    category: str,
    priority: str,
    summary: str,
    idempotency_key: str | None = None,
    db_path: str | Path | None = None,
    simulate_timeout_once: bool | None = None,
) -> dict[str, Any]:
    """Create a ticket or return existing one for the same idempotency_key.

    If timeout simulation is active, persists the ticket first and then raises TimeoutError
    to simulate a created-then-timeout upstream failure.
    """
    global SIMULATE_TIMEOUT_ONCE

    key = idempotency_key or make_idempotency_key(user, category, summary)
    existing = lookup_by_key(key, db_path=db_path)
    if existing:
        return existing

    number = _next_ticket_number(db_path=db_path)
    now_iso = db.utc_now_iso()
    with db.get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO tickets (number, idempotency_key, user, category, priority, summary, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, 'Open', ?)
            """,
            (number, key, user, category, priority, summary[:240], now_iso),
        )

    should_timeout = SIMULATE_TIMEOUT_ONCE if simulate_timeout_once is None else simulate_timeout_once
    if should_timeout:
        if simulate_timeout_once is None:
            SIMULATE_TIMEOUT_ONCE = False
        raise TimeoutError("Mock ticket API timed out after ticket creation")

    created = lookup_by_key(key, db_path=db_path)
    assert created is not None
    return created


def create_ticket_safe(
    user: str,
    category: str,
    priority: str,
    summary: str,
    idempotency_key: str | None = None,
    db_path: str | Path | None = None,
    simulate_timeout_once: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Retry-safe ticket creation returning (ticket, timeout_recovered)."""
    key = idempotency_key or make_idempotency_key(user, category, summary)
    try:
        ticket = create_ticket(
            user=user,
            category=category,
            priority=priority,
            summary=summary,
            idempotency_key=key,
            db_path=db_path,
            simulate_timeout_once=simulate_timeout_once,
        )
        return ticket, False
    except TimeoutError:
        existing = lookup_by_key(key, db_path=db_path)
        if existing:
            return existing, True
        ticket = create_ticket(
            user=user,
            category=category,
            priority=priority,
            summary=summary,
            idempotency_key=key,
            db_path=db_path,
            simulate_timeout_once=False,
        )
        return ticket, True
