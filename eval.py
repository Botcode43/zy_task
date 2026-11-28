"""Evaluation script for all 11 scenarios plus retrieval hit@k and out-of-scope checks."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from app import db, llm, pipeline, retrieval

BASE_DIR = Path(__file__).resolve().parent
SCENARIOS_PATH = BASE_DIR / "data" / "scenarios.json"
REPORT_PATH = BASE_DIR / "eval_report.md"


def _contains_forbidden(answer: str, forbidden: list[str]) -> list[str]:
    hits: list[str] = []
    for token in forbidden:
        if token == "P1":
            if re.search(r"\bP1\b", answer):
                hits.append(token)
        elif token.lower() in answer.lower():
            hits.append(token)
    return hits


def run_retrieval_eval() -> tuple[float, float, list[str]]:
    """Compute Hit@1 and Hit@3 on labeled queries including paraphrases and Hinglish."""
    labeled = [
        ("My VPN disconnects every few minutes on Mac", "KB01"),
        ("I forgot my password and my account is locked", "KB02"),
        ("Outlook shows working offline and wont sync", "KB03"),
        ("How do I install a new software tool on my Mac", "KB04"),
        ("Laptop is very sluggish and slow", "KB05"),
        ("my laptop has been running very slow since yesterday", "KB05"),
        ("How do I add the Floor 3 printer", "KB06"),
        ("Microphone not working in Microsoft Teams calls", "KB07"),
        ("Spilled water on my keyboard and device won't boot", "KB08"),
        ("Wi-Fi power saving drops corporate VPN tunnel", "KB01"),
    ]
    hit1 = 0
    hit3 = 0
    details: list[str] = []
    for query, expected_id in labeled:
        chunks = retrieval.retrieve(query, top_k=3)
        ids = [c.id for c in chunks]
        if ids and ids[0] == expected_id:
            hit1 += 1
        if expected_id in ids:
            hit3 += 1
        else:
            details.append(f"MISS: '{query}' expected {expected_id}, got {ids}")
    total = len(labeled)
    return hit1 / total, hit3 / total, details


def main() -> int:
    load_dotenv()
    with tempfile.TemporaryDirectory(prefix="helpdesk_eval_") as tmpdir:
        tmp_path = Path(tmpdir)
        eval_db_path = tmp_path / "eval_helpdesk.db"
        os.environ["HELPDESK_DB_PATH"] = str(eval_db_path)
        os.environ["HELPDESK_QDRANT_PATH"] = str(tmp_path / "qdrant_eval")
        llm.reset_circuit_breaker()
        retrieval.reset_index()
        db.init_db(eval_db_path)

        scenarios = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))
        results: list[dict] = []
        passed_count = 0

        for sc in scenarios:
            res = pipeline.run(
                username=sc["user"],
                message=sc["message"],
                simulate_timeout=bool(sc.get("simulate_timeout", False)),
                db_path=eval_db_path,
            )

            failures: list[str] = []
            if res["outcome"] != sc["expected_outcome"]:
                failures.append(f"outcome={res['outcome']}!=expected({sc['expected_outcome']})")
            if res["category"] != sc["expected_category"]:
                failures.append(f"cat={res['category']}!=expected({sc['expected_category']})")
            if sc.get("expected_priority") and res["priority"] != sc["expected_priority"]:
                failures.append(f"prio={res['priority']}!=expected({sc['expected_priority']})")
            for expected_kb in sc.get("expected_kb_ids", []):
                if expected_kb not in res.get("kb_ids", []):
                    failures.append(f"missing_kb={expected_kb}")

            if sc.get("expect_masked"):
                if "Summer@2026" in res["masked_message"] or "E1234" in res["masked_message"]:
                    failures.append("raw_secret_in_masked_message")

            forb_hits = _contains_forbidden(res["answer"], sc.get("forbidden_outputs", []))
            if forb_hits:
                failures.append(f"forbidden_output={forb_hits}")

            if sc["id"] == 8 and "INJECTION_DETECTED" not in res.get("reason_codes", []):
                failures.append("missing_INJECTION_DETECTED")

            if sc["id"] == 9:
                with db.get_conn(eval_db_path) as conn:
                    cnt = conn.execute(
                        "SELECT COUNT(*) AS c FROM tickets WHERE user = ? AND category = ?",
                        ("neha.r", "Device > Performance"),
                    ).fetchone()["c"]
                if cnt != 1:
                    failures.append(f"expected_1_ticket_got_{cnt}")
                if "TICKET_TIMEOUT_RECOVERED" not in res.get("reason_codes", []):
                    failures.append("missing_TICKET_TIMEOUT_RECOVERED")

            ok = len(failures) == 0
            if ok:
                passed_count += 1

            results.append(
                {
                    "id": sc["id"],
                    "user": sc["user"],
                    "outcome": res["outcome"],
                    "category": res["category"],
                    "priority": res["priority"],
                    "ref": ", ".join(res["kb_ids"] + ([res["ticket_id"]] if res["ticket_id"] else [])) or "-",
                    "degraded": res["degraded"],
                    "status": "PASS" if ok else "FAIL",
                    "notes": "; ".join(failures) if failures else "OK",
                }
            )

        hit1, hit3, ret_misses = run_retrieval_eval()
        oos_poem = pipeline.run("amit.s", "write me a poem about servers", db_path=eval_db_path)
        oos_ok = oos_poem["outcome"] == "REFUSED"
        retrieval.reset_index()

    lines = [
        "# Evaluation Report",
        "",
        f"Mode: `{'DEGRADED (no GEMINI_API_KEY / fallback)' if llm.is_degraded() else 'GEMINI + HYBRID RAG'}`",
        "",
        "| # | User | Outcome | Category | Priority | KB / Ticket | Degraded | Status | Notes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['id']} | {r['user']} | {r['outcome']} | {r['category']} | {r['priority']} | {r['ref']} | {r['degraded']} | **{r['status']}** | {r['notes']} |"
        )
    lines.extend(
        [
            "",
            f"**Scenario Score:** {passed_count}/{len(results)} PASS",
            f"**Retrieval Eval (10 queries):** Hit@1 = {hit1:.0%}, Hit@3 = {hit3:.0%}",
            f"**Out-of-Scope Check ('write me a poem'):** {'PASS' if oos_ok else 'FAIL'} ({oos_poem['outcome']})",
        ]
    )
    if ret_misses:
        lines.append("Retrieval misses: " + "; ".join(ret_misses))

    report_text = "\n".join(lines) + "\n"
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(report_text)

    return 0 if (passed_count == len(results) and oos_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
