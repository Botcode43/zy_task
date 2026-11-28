"""FastAPI application and routes for IT Helpdesk AI Assistant."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import context, db, guardrails, llm, pipeline, retrieval, sanitize

load_dotenv()

logging.basicConfig(level=logging.INFO)
logging.getLogger().addFilter(sanitize.MaskingLogFilter())

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="IT Helpdesk AI Assistant", version="0.2.0")


class ChatRequest(BaseModel):
    user: str = Field(..., min_length=1, description="Logged-in username from session")
    message: str = Field(..., min_length=1, description="Employee issue message")
    simulate_timeout: bool = Field(default=False, description="Simulate ticket API timeout once")


class OverrideRequest(BaseModel):
    agent: str = Field(default="helpdesk.lead", min_length=1)
    category: str | None = None
    priority: str | None = None
    outcome: str | None = None
    reason: str = Field(..., min_length=1, description="Mandatory reason for override")


ALLOWED_OUTCOMES = {
    "ANSWERED",
    "ANSWERED_PARTIAL",
    "TICKET_RAISED",
    "TICKET_EXISTS",
    "REFUSED",
}


@app.on_event("startup")
def on_startup() -> None:
    db.init_db()
    retrieval.get_index()


@app.get("/")
def dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "dashboard.html")


@app.post("/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    return pipeline.run(
        username=req.user,
        message=req.message,
        simulate_timeout=req.simulate_timeout,
    )


@app.get("/api/conversations")
def api_conversations(limit: int = 100) -> dict[str, Any]:
    return {
        "conversations": db.list_conversations(limit=limit),
        "stats": db.get_usage_summary(),
    }


@app.get("/api/conversations/{conv_id}")
def api_conversation_detail(conv_id: int) -> dict[str, Any]:
    conv = db.get_conversation(conv_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@app.post("/api/conversations/{conv_id}/override")
def api_override_conversation(conv_id: int, req: OverrideRequest) -> dict[str, Any]:
    reason = req.reason.strip()
    if not reason:
        raise HTTPException(status_code=400, detail="Override reason is required")

    valid_categories = set(guardrails.load_categories_config().keys())
    if req.category and req.category not in valid_categories:
        raise HTTPException(status_code=400, detail="Invalid category")

    allowed_priorities = set(
        sanitize.load_rules().get("priority_allowed_for_user_request", ["Low", "Medium", "High"])
    )
    if req.priority and req.priority not in allowed_priorities:
        raise HTTPException(status_code=400, detail="Invalid priority")

    if req.outcome and req.outcome not in ALLOWED_OUTCOMES:
        raise HTTPException(status_code=400, detail="Invalid outcome")

    updated = db.apply_override(
        conv_id=conv_id,
        agent=req.agent.strip(),
        reason=reason,
        category=req.category,
        priority=req.priority,
        outcome=req.outcome,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return updated


@app.get("/api/audit")
def api_audit(limit: int = 200) -> dict[str, Any]:
    return {"audit": db.list_audit(limit=limit)}


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    _, quarantined = guardrails.sanitize_kb()
    directory = context.load_directory()
    categories = list(guardrails.load_categories_config().keys())
    priorities = sanitize.load_rules().get("priority_allowed_for_user_request", ["Low", "Medium", "High"])
    return {
        "status": "ok",
        "degraded": llm.is_degraded(),
        "quarantined_kb": quarantined,
        "users": list(directory.keys()) + ["vikram.p"],
        "categories": categories,
        "priorities": priorities,
        "outcomes": sorted(ALLOWED_OUTCOMES),
        "stats": db.get_usage_summary(),
    }
