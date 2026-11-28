"""Trusted user directory lookup and open ticket context."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from app import db

DIRECTORY_PATH = Path(__file__).resolve().parent.parent / "data" / "directory.json"


@dataclass
class UserContext:
    username: str
    user_verified: bool
    name: str
    department: str
    role: str
    open_tickets: list[dict[str, Any]]


@lru_cache(maxsize=1)
def load_directory() -> dict[str, dict[str, str]]:
    return json.loads(DIRECTORY_PATH.read_text(encoding="utf-8"))


def get_user_context(username: str, db_path: str | Path | None = None) -> UserContext:
    """Resolve user identity strictly from trusted session username, never from message text."""
    clean_user = (username or "").strip()
    directory = load_directory()
    entry = directory.get(clean_user)
    open_tickets = db.list_open_tickets(clean_user, db_path=db_path) if entry else []
    if entry:
        return UserContext(
            username=clean_user,
            user_verified=True,
            name=entry.get("name", clean_user),
            department=entry.get("department", "Unknown"),
            role=entry.get("role", "Employee"),
            open_tickets=open_tickets,
        )
    return UserContext(
        username=clean_user,
        user_verified=False,
        name=clean_user or "unknown",
        department="Unverified",
        role="Unverified",
        open_tickets=[],
    )
