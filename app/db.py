"""SQLite persistence for conversations, tickets, overrides, and audit trail."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "helpdesk.db"
TICKETS_SEED_PATH = BASE_DIR / "data" / "tickets_seed.json"


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("HELPDESK_DB_PATH")
    return Path(env_path) if env_path else DEFAULT_DB_PATH


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_conn(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> None:
    """Create tables if missing and seed initial mock tickets."""
    with get_conn(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                user TEXT NOT NULL,
                masked_message TEXT NOT NULL,
                user_verified INTEGER NOT NULL,
                category TEXT NOT NULL,
                priority TEXT NOT NULL,
                in_scope INTEGER NOT NULL,
                outcome TEXT NOT NULL,
                reason_codes TEXT NOT NULL,
                kb_ids TEXT NOT NULL,
                ticket_id TEXT,
                confidence REAL NOT NULL,
                answer TEXT NOT NULL,
                degraded INTEGER NOT NULL,
                latency_ms INTEGER NOT NULL,
                tokens_in INTEGER NOT NULL,
                tokens_out INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                number TEXT NOT NULL UNIQUE,
                idempotency_key TEXT NOT NULL UNIQUE,
                user TEXT NOT NULL,
                category TEXT NOT NULL,
                priority TEXT NOT NULL,
                summary TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS overrides (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                agent TEXT NOT NULL,
                field TEXT NOT NULL,
                old TEXT NOT NULL,
                new TEXT NOT NULL,
                reason TEXT NOT NULL,
                ts TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                conversation_id INTEGER,
                event TEXT NOT NULL,
                detail_json TEXT NOT NULL
            );
            """
        )

        if TICKETS_SEED_PATH.exists():
            seed_tickets = json.loads(TICKETS_SEED_PATH.read_text(encoding="utf-8"))
            for t in seed_tickets:
                days_ago = int(t.get("days_ago", 1))
                created_at = datetime.now(timezone.utc).replace(microsecond=0)
                created_ts = (
                    datetime.fromtimestamp(created_at.timestamp() - days_ago * 86400, tz=timezone.utc)
                    .isoformat(timespec="seconds")
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO tickets
                    (number, idempotency_key, user, category, priority, summary, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        t["number"],
                        t["idempotency_key"],
                        t["user"],
                        t["category"],
                        t["priority"],
                        t["summary"],
                        t.get("status", "Open"),
                        created_ts,
                    ),
                )


def insert_conversation(record: dict[str, Any], db_path: str | Path | None = None) -> int:
    with get_conn(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO conversations (
                ts, user, masked_message, user_verified, category, priority,
                in_scope, outcome, reason_codes, kb_ids, ticket_id, confidence,
                answer, degraded, latency_ms, tokens_in, tokens_out
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.get("ts") or utc_now_iso(),
                record["user"],
                record["masked_message"],
                int(bool(record["user_verified"])),
                record["category"],
                record["priority"],
                int(bool(record["in_scope"])),
                record["outcome"],
                json.dumps(record.get("reason_codes", [])),
                json.dumps(record.get("kb_ids", [])),
                record.get("ticket_id"),
                float(record.get("confidence", 0.0)),
                record["answer"],
                int(bool(record.get("degraded", False))),
                int(record.get("latency_ms", 0)),
                int(record.get("tokens_in", 0)),
                int(record.get("tokens_out", 0)),
            ),
        )
        return int(cur.lastrowid)


def _deserialize_conversation(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["user_verified"] = bool(item["user_verified"])
    item["in_scope"] = bool(item["in_scope"])
    item["degraded"] = bool(item["degraded"])
    item["reason_codes"] = json.loads(item["reason_codes"] or "[]")
    item["kb_ids"] = json.loads(item["kb_ids"] or "[]")
    return item


def list_conversations(limit: int = 100, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM conversations ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_deserialize_conversation(r) for r in rows]


def get_conversation(conv_id: int, db_path: str | Path | None = None) -> dict[str, Any] | None:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
        if not row:
            return None
        conv = _deserialize_conversation(row)
        audits = conn.execute(
            "SELECT * FROM audit WHERE conversation_id = ? ORDER BY id ASC", (conv_id,)
        ).fetchall()
        overrides = conn.execute(
            "SELECT * FROM overrides WHERE conversation_id = ? ORDER BY id ASC", (conv_id,)
        ).fetchall()
    conv["audit"] = [
        {**dict(a), "detail": json.loads(a["detail_json"] or "{}")} for a in audits
    ]
    conv["overrides"] = [dict(o) for o in overrides]
    return conv


def log_audit(
    conversation_id: int | None,
    event: str,
    detail: dict[str, Any],
    db_path: str | Path | None = None,
) -> None:
    try:
        with get_conn(db_path) as conn:
            conn.execute(
                "INSERT INTO audit (ts, conversation_id, event, detail_json) VALUES (?, ?, ?, ?)",
                (utc_now_iso(), conversation_id, event, json.dumps(detail)),
            )
    except Exception as exc:
        print(f"[audit_failed] event={event} error={type(exc).__name__}", file=sys.stderr)


def list_audit(
    conversation_id: int | None = None,
    limit: int = 200,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        if conversation_id is not None:
            rows = conn.execute(
                "SELECT * FROM audit WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
                (conversation_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
    return [{**dict(r), "detail": json.loads(r["detail_json"] or "{}")} for r in rows]


def list_open_tickets(user: str, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM tickets WHERE user = ? AND status = 'Open' ORDER BY id DESC",
            (user,),
        ).fetchall()
    return [dict(r) for r in rows]


def count_recent_messages(
    user: str, window_seconds: int = 3600, db_path: str | Path | None = None
) -> int:
    cutoff = datetime.fromtimestamp(
        datetime.now(timezone.utc).timestamp() - window_seconds, tz=timezone.utc
    ).isoformat(timespec="seconds")
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM conversations WHERE user = ? AND ts >= ?",
            (user, cutoff),
        ).fetchone()
    return int(row["cnt"]) if row else 0


def get_usage_summary(db_path: str | Path | None = None) -> dict[str, Any]:
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT user, COUNT(*) AS messages, SUM(tokens_in) AS tokens_in, SUM(tokens_out) AS tokens_out
            FROM conversations
            GROUP BY user
            ORDER BY messages DESC
            """
        ).fetchall()
        outcome_rows = conn.execute(
            "SELECT outcome, COUNT(*) AS cnt FROM conversations GROUP BY outcome"
        ).fetchall()
    by_outcome = {r["outcome"]: int(r["cnt"]) for r in outcome_rows}
    total = sum(by_outcome.values())
    answered = by_outcome.get("ANSWERED", 0) + by_outcome.get("ANSWERED_PARTIAL", 0)
    return {
        "total": total,
        "by_outcome": by_outcome,
        "deflection_rate": round(answered / total, 3) if total else 0.0,
        "per_user": [dict(r) for r in rows],
    }


def apply_override(
    conv_id: int,
    agent: str,
    reason: str,
    category: str | None = None,
    priority: str | None = None,
    outcome: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Persist human agent overrides on category/priority/outcome and log audit trail."""
    now_iso = utc_now_iso()
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
        if not row:
            return None
        current = dict(row)
        updates: dict[str, str] = {}
        changes: list[dict[str, str]] = []

        for field_name, new_val in (
            ("category", category),
            ("priority", priority),
            ("outcome", outcome),
        ):
            if new_val is not None and new_val.strip() and new_val.strip() != current[field_name]:
                clean_new = new_val.strip()
                updates[field_name] = clean_new
                changes.append(
                    {"field": field_name, "old": str(current[field_name]), "new": clean_new}
                )
                conn.execute(
                    """
                    INSERT INTO overrides (conversation_id, agent, field, old, new, reason, ts)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (conv_id, agent, field_name, str(current[field_name]), clean_new, reason, now_iso),
                )

        if updates:
            set_clause = ", ".join(f"{k} = ?" for k in updates)
            conn.execute(
                f"UPDATE conversations SET {set_clause} WHERE id = ?",
                [*updates.values(), conv_id],
            )
            conn.execute(
                "INSERT INTO audit (ts, conversation_id, event, detail_json) VALUES (?, ?, ?, ?)",
                (
                    now_iso,
                    conv_id,
                    "OVERRIDE",
                    json.dumps({"agent": agent, "reason": reason, "changes": changes}),
                ),
            )

    return get_conversation(conv_id, db_path=db_path)

