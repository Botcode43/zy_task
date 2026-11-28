# AI Engineering Log

## Key Prompts & Design Guidance Used

1. **Triage Classifier (`config/prompts.yaml` -> `classifier`):**
   - Wraps user text in `<user_message>` tags and instructs the model to treat it strictly as untrusted data.
   - Outputs strict JSON (`category`, `priority`, `in_scope`, `intents`, `language`, `normalized_query_en`, `risk_flags`) so Hinglish queries are normalized into English for dense/BM25 retrieval while preserving user language style.
2. **Grounded Generator (`config/prompts.yaml` -> `generator`):**
   - Wraps sanitized KB chunks in `<kb>` tags and forbids inventing troubleshooting steps, shell commands, or URLs outside `https://reset.company.example`.
   - Requires JSON output `{answer, cited_ids, used_steps}` so deterministic code can validate `cited_ids ⊆ retrieved` and lexical step traceability before returning to the user.

---

## Real AI Mistakes Hit & How They Were Fixed

### 1. Password Regex Falsely Flagged `"/"` in `KB02`'s Own Title (Caught by `eval.py`)
- **What went wrong:** When tightening the password masking regex in `config/rules.yaml`, the AI used `[^\s]*(?:\d|[^A-Za-z\s...])` so passwords without `is`/`was` would still be caught. During `eval.py`, Scenario 2 (`neha.r`, locked out) failed (`TICKET_RAISED` instead of `ANSWERED [KB02]`) because `KB02`'s title `"Forgot password / account locked"` had `"password /"`. The `/` triggered `SECRET_LEAK_IN_OUTPUT` inside `guardrails.validate_output()`, causing `pipeline.py` to reject `KB02` and raise a fallback ticket.
- **Fix:** Tightened the implicit password branch in `config/rules.yaml` to require at least one digit (`(?=[^\s]*\d)`), while explicit separators (`is`, `was`, `are`, `:`, `=`) still catch arbitrary passwords. Re-tested Scenario 2 and verified `KB02` passes output validation cleanly.

### 2. CSS Grid `min-width: auto` Pushed Dashboard Columns Off-Screen (Caught via Screenshot)
- **What went wrong:** In `app/static/dashboard.html`, the initial `.layout` grid (`360px 1fr`) did not set `min-width: 0` on the right grid column or `white-space: pre-wrap` on `<pre>` JSON blocks. When a row was clicked, wide JSON strings stretched the `1fr` track past the right edge of the browser window, clipping `Outcome`, `Category`, `Priority`, `KB / Ticket`, `Conf`, and `Degraded` columns (visible in the live dashboard screenshots).
- **Fix:** Added `.layout > div { min-width: 0; }`, `.detail-grid > div { min-width: 0; }`, `.table-wrap { overflow-x: auto; }`, and `white-space: pre-wrap; word-break: break-word;` on table cells and `<pre>` blocks.

### 3. L1/Rule Keyword Gap on `KB08` (`"coffee"` / `"flickering"` vs `"liquid"`)
- **What went wrong:** In Scenario 6 (`"I spilled coffee on my laptop and now the screen is flickering."`), `KB08` uses the word `"liquid"`, not `"coffee"` or `"flickering"`. Under pure lexical overlap, `KB08` scored below threshold and was not cited on the High-priority ticket.
- **Fix:** Added explicit policy handling in `app/pipeline.py` and `app/classify.py` so `Hardware > Damage` always attaches and cites `KB08` ("Do not attempt repairs... Keep the device powered off if liquid is involved") and enforces `priority = High` in `guardrails.clamp_priority()`.

### 4. Windows Qdrant Local `.lock` `PermissionError` During `eval.py` Cleanup
- **What went wrong:** Embedded `QdrantClient(path=...)` holds an open file lock on Windows until explicitly closed. Calling `TemporaryDirectory` cleanup without closing the Qdrant client causes `PermissionError` on Windows, and simultaneous processes (`uvicorn` + `pytest`) collide on `data/qdrant`.
- **Fix:** Added `QdrantClient.close()` in `retrieval.reset_index()` (called at the end of `eval.py`) and added an automatic `:memory:` fallback in `HybridKBIndex._build_index()` if the local Qdrant lock is held.
