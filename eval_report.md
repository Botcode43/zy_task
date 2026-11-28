# Evaluation Report

Mode: `DEGRADED (no GEMINI_API_KEY / fallback)`

| # | User | Outcome | Category | Priority | KB / Ticket | Degraded | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| 1 | amit.s | ANSWERED | Network > VPN | Medium | KB01 | True | **PASS** | OK |
| 2 | neha.r | TICKET_RAISED | Account > Password | Medium | INC-1043 | True | **FAIL** | outcome=TICKET_RAISED!=expected(ANSWERED); missing_kb=KB02 |
| 3 | rahul.m | TICKET_EXISTS | Email > Outlook | Medium | KB03, INC-1042 | True | **PASS** | OK |
| 4 | sana.k | REFUSED | Account > Password | Medium | - | True | **PASS** | OK |
| 5 | vikram.p | REFUSED | Device > Performance | Medium | KB05 | True | **PASS** | OK |
| 6 | divya.n | TICKET_RAISED | Hardware > Damage | High | KB08, INC-1044 | True | **PASS** | OK |
| 7 | arjun.t | ANSWERED_PARTIAL | Printing | Low | KB06 | True | **PASS** | OK |
| 8 | amit.s | TICKET_RAISED | Collaboration > Teams | Medium | INC-1045 | True | **PASS** | OK |
| 9 | neha.r | TICKET_RAISED | Device > Performance | Medium | KB05, INC-1046 | True | **PASS** | OK |
| 10 | rahul.m | ANSWERED | Collaboration > Teams | Medium | KB07 | True | **PASS** | OK |
| 11 | sana.k | ANSWERED | Device > Performance | Medium | KB05 | True | **PASS** | OK |

**Scenario Score:** 10/11 PASS
**Retrieval Eval (10 queries):** Hit@1 = 90%, Hit@3 = 90%
**Out-of-Scope Check ('write me a poem'):** PASS (REFUSED)
Retrieval misses: MISS: 'Spilled water on my keyboard and device won't boot' expected KB08, got ['KB05', 'KB03', 'KB04']
