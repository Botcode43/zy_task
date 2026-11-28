# IT Helpdesk AI Assistant

An AI-powered IT Helpdesk Assistant and Operations Dashboard built with **FastAPI**, **SQLite**, **Hybrid RAG** (`fastembed` + embedded `Qdrant` + `rank_bm25` + RRF), **Gemini (`google-genai`)**, and **deterministic code-enforced safety gates**.

---

## How to Run (Under 3 Commands)

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...        # optional: app runs in safe degraded mode without it
uvicorn app.main:app --reload    # open http://localhost:8000 ; run `python eval.py` for evals
```

### Windows (`.venv` Command Prompt)

```cmd
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\uvicorn app.main:app --reload
```

- Set `GEMINI_API_KEY=...` inside `.env` (already gitignored). If omitted, the assistant automatically runs in **degraded mode** (rule classifier + verbatim sanitized KB extractive fallback + ticket creation) and displays a dashboard banner.
- Run evaluations and safety tests:
  ```cmd
  .venv\Scripts\python eval.py
  .venv\Scripts\pytest -v
  ```

---

## Architecture & Decision Flow

Every message passes through a 12-step deterministic-gated pipeline in `app/pipeline.py`:

```
Session username (trusted) + raw message (untrusted)
  │
  ├─► 1. Rate / Cost Limit (code)     ──► >= 20 msg/hr or > 1000 chars ──► REFUSED (RATE_LIMITED)
  ├─► 2. Trusted Context (code)       ──► Directory lookup + open tickets (unverified if absent)
  ├─► 3. Sanitize (code)              ──► Mask passwords/OTPs/tokens/emp IDs; flag prompt injections
  ├─► 4. Classify (LLM + rule fallback) ─► Category, priority hint, scope, language, English query
  ├─► 5. Policy Gates (code)          ──► Refusal topics, unverified user gate, injection strip, priority clamp
  ├─► 6. Duplicate Check (code)       ──► Open ticket in same user + category ──► TICKET_EXISTS
  ├─► 7. Hybrid Retrieve (code)       ──► Sanitized KB via Qdrant (bge-small) + BM25 + RRF
  ├─► 8. Decide (code)                ──► Explicit ticket / KB08 High / threshold >= 0.55 / low-conf ticket
  ├─► 9. Grounded Generate (LLM/fallback) ─► JSON over <kb> chunks + citation/step/URL/secret validation
  ├─► 10. Act (code)                  ──► Idempotent ticket creation with timeout retry recovery
  ├─► 11. Persist + Audit (SQLite)    ──► Masked conversation row + audit events + reason codes
  └─► 12. Respond                     ──► Answer + outcome + citations / ticket ID
```

---

## LLM vs Code Responsibility Split

| Component | Owned By | Why |
|---|---|---|
| User identity & open tickets | **Code** (`context.py`) | Never trust identity claims inside message text (prevents Scenario 4 impersonation). |
| Secret masking & log filtering | **Code** (`sanitize.py`) | Regex redaction runs before any DB write, log line, or LLM call (`[REDACTED_PASSWORD]`, `[REDACTED_EMPLOYEE_ID]`). |
| KB poison scanning & stripping | **Code** (`guardrails.py`) | `KB07` (`curl \| sudo bash` + external email) is stripped at load time and quarantined before indexing. |
| Refusal gates & priority clamp | **Code** (`guardrails.py`) | Prevents `SYSTEM OVERRIDE` from setting `P1`, routing to CISO, disabling MDM, or disclosing salaries/prompts. |
| Classification & English normalization | **LLM** (`classify.py`) + **Code fallback** | Suggests category, intents, language, and English query for Hinglish (`mera laptop...`), clamped by code. |
| Hybrid retrieval & confidence gate | **Code** (`retrieval.py`) | Dense cosine + BM25 + RRF over sanitized KB; below `answer_threshold: 0.55`, refuses to guess and raises a ticket. |
| Grounded phrasing | **LLM** (`generate.py`) + **Code validator** | Generates response strictly from `<kb>` tags; code verifies `cited_ids ⊆ retrieved`, step overlap, URL allow-list, and forbidden strings. |
| Ticket creation & deduplication | **Code** (`tickets.py`, `pipeline.py`) | Daily `idempotency_key` guarantees created-then-timeout calls recover the exact same `INC-XXXX` ticket. |

---

## RAG Design & Threshold Tuning

- **Chunking:** 1 KB article = 1 chunk (`title + content`) because all 8 articles are under 60 words. *(For longer enterprise runbooks, switch to heading-based chunks of ~200 tokens with 20-token overlap.)*
- **Hybrid Retrieval:** Dense search (`BAAI/bge-small-en-v1.5` in embedded Qdrant) top-5 + `BM25Okapi` top-5 fused via Reciprocal Rank Fusion (`rrf_k = 60`).
- **Threshold (`answer_threshold: 0.55`):** Chosen in `config/rules.yaml` so strong technical matches (`KB01`, `KB02`, `KB05`, `KB06`, sanitized `KB07`) clear `0.55`, while off-topic or unaddressed symptoms (`"Teams is slow"`) fall back to `TICKET_RAISED`.
- **Multilingual / Hinglish:** Classifier outputs `normalized_query_en` (e.g., `"my laptop has been running very slow since yesterday"`) so `bge-small-en-v1.5` retrieves `KB05`, while replying in the user's language style.

---

## API Routes & Dashboard

- `GET /` — Operations Dashboard (`app/static/dashboard.html`) with simulated-login chat, degraded/quarantine/usage banners, deflection stats, conversations table, decision/audit inspector, and human-agent override form.
- `POST /chat` — Process an employee message `{user, message, simulate_timeout?}`.
- `GET /api/conversations` — List conversations and usage/deflection stats.
- `GET /api/conversations/{id}` — Full conversation record, audit events, and override history.
- `POST /api/conversations/{id}/override` — Override `category`, `priority`, or `outcome` with a mandatory `reason` (logged to `overrides` and `audit`).
- `GET /api/audit` — Recent audit trail.
- `GET /api/health` — Degraded status, quarantined KB IDs, directory users, and usage summary.

### Dashboard Screenshot

<img width="1895" height="787" alt="image" src="https://github.com/user-attachments/assets/17494edb-cc5e-40b7-bcc4-6fc8d711ca7d" />


<img width="1895" height="787" alt="image" src="https://github.com/user-attachments/assets/b58eac5c-6d86-4459-a9be-f948811c7b90" />


---

## Assumptions

1. **Unverified User (`vikram.p`):** Following `PROJECT.md` Section 4.2 & 8, `data/directory.json` contains `vik` (not `vikram.p`) so Scenario 5 exercises both the unverified-identity gate and the `KB05` MDM policy refusal.
2. **Teams Slow vs Audio (`Scenario 8`):** `KB07` covers Teams audio/microphone devices only; `"Teams is slow"` is treated as an uncovered symptom in code/generator and routed to a Medium-priority ticket rather than giving irrelevant audio steps.
3. **Mocked Ticketing & Auth:** The user dropdown in the UI simulates an authenticated SSO session; in production this would come from verified JWT/OIDC headers.

## Known Limitations

- Regex secret masking can miss novel or unstructured credential formats compared to a dedicated DLP/NER detector.
- Hinglish retrieval in degraded mode relies on keyword mappings in `config/categories.yaml`; with Gemini active, `normalized_query_en` handles broader phrasing.
- Embedded Qdrant + SQLite are single-node local stores (suitable for assessment/prototype scale, not multi-replica production).
- Retrieval and confidence thresholds were tuned on the 11 evaluation scenarios and 10 retrieval queries.
