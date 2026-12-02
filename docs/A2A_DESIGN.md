# GlucoPulse as an A2A agent: API and security design

Status: **Decided 2026-11-28 to 2026-11-30; build steps 1 (facade prerequisites) and 2 (front door) merged on
2026-11-30.** Step 3 (`forecast`) is built; `glucose-report` is not.
Revised after a security review and a clinical safety review (§12), then for the decisions in §11.

**Version 1 uses no language model.** Reports are produced by fixed rules and code.

Goal: let another organisation's agent ask GlucoPulse for a glucose forecast or a clinician-reviewed report over the
Agent2Agent (A2A) protocol, without weakening the guarantees the project already has.

- **First caller:** a simulated hospital agent that we write.
- **Data:** v1 serves **synthetic patients only**, listed in a registry (§9). The current database also holds public
  de-identified research data from real people (AZT1D); v1 cannot grant it.

Non-goals: approving or editing a report over A2A, push notifications, follow-up messages on a task, caller-supplied
glucose data, real or research-subject data, paging or emergency alerting, splitting GlucoPulse into several agents.

## 1. Principles

1. **One front door, ordinary services behind it.** Ingestion, storage, the ONNX model, the alert rule and the report
   rules are services with repeatable output. Only the edge speaks A2A. The multi-agent triage panel did not beat the
   simple baseline (docs/TRIAGE.md §4); nothing here is split into several agents.
2. **One gate for data.** The A2A server reads patient data only through the FHIR facade. It never queries the readings
   or alerts tables.
3. **Identity and patient come from verified credentials and structured fields,** never from message text or anything
   a model produced.
4. **No token passthrough.** The caller's token stops at the A2A server. The facade gets a different token.
5. **Every number traces to a reading or a forecast model output.** Code computes and writes it (§7).
6. **No report leaves without review.** The process that drafts it cannot approve it.
7. **Fail closed.** Missing configuration, identity, grant, complete data or review means no result.
8. **Do not rely on library defaults.** Every check the design needs is enforced in our code and tested over HTTP.

## 2. Architecture and trust boundaries

```
 simulated hospital agent                          (untrusted: all request content)
        │  A2A 1.0 over HTTPS, OAuth token aud = A2A server
 ┌──────▼───────────────── trust boundary: GlucoPulse ─────────────────────────────┐
 │  A2A server (own process)                                                       │
 │   ① HTTP middleware: auth, body cap, rate limit, header filter                  │
 │   ② request gate: strict schema, grant, dedup, refused features                 │
 │   ③ a2a-sdk handler ──► task store (own DB role)                                │
 │   ④ executor                                                                    │
 │      ├─ forecast ─────────────► FHIR facade $forecast ──► ONNX model            │
 │      └─ glucose-report ─► report rules (code) ─► FHIR facade                    │
 │                               │ draft + data snapshot                           │
 │                               ▼                                                 │
 │                          review store ◄── reviewer service (own credential)     │
 │                               │ decision                                        │
 │   ⑤ release worker: one code path, compare-and-swap on the task                 │
 └─────────────────────────────────────────────────────────────────────────────────┘
        a token issuer (separate service) signs the facade tokens (§5.2)
```

Gates ① and ② run **before** the library touches the task store. Untrusted: every message, part, metadata field,
header and id the caller sends; free text from the record; every model output. Trusted only after verification: token
claims (signature, `iss`, `aud`, `exp`, pinned algorithm). No data goes to a model provider.

## 3. Protocol and library

- **Spec:** A2A 1.0 (project release 1.0.1), JSON-RPC binding only.
- **Library:** `a2a-sdk` 1.x used directly. Do **not** install `strands-agents[a2a]`: it pins
  `a2a-sdk>=0.3.0,<0.4.0` (checked in strands-agents 1.59.0 and 1.68.0).
- **Compatibility checked:** `a2a-sdk[http-server,sql]==1.3.1` installs in a clean venv (SQLAlchemy 2.1.9) and
  `VersionedDatabaseTaskStore` imports. Nothing was run beyond import. It also installed beside
  `strands-agents==1.59.0`, which v1 does not need.
- **Environment:** a new `agents/a2a/requirements.txt`, its own venv and container, versions pinned exactly (this
  design depends on 1.3.1 behaviour). The server talks HTTP to the facade, so it never shares a process with torch or
  onnxruntime.
- **Version header:** exactly `1.0`. A missing or empty `A2A-Version` means 0.3 and is rejected. The library accepts any
  1.x, so our code makes this check.

### 3.1 Library defaults we must override (a2a-sdk 1.3.1)

| Default behaviour | Our rule |
|---|---|
| An unexpected exception is returned to the caller as `str(e)` and logged. A validation error can contain draft text. | The executor catches everything, sets `FAILED` with a fixed code, never re-raises. The HTTP boundary maps every error to a fixed code. Exception text is not logged. Error responses are rebuilt from the code alone by overriding two private methods of the library's dispatcher. |
| A new message with the `taskId` of an unfinished task runs the executor again. | The gate rejects any `SendMessage` that has a `taskId`. |
| No `messageId` deduplication: a resend makes a second task and second run. | The gate reserves a unique (owner, `messageId`) row with a content hash, atomically, before the library runs. |
| Unknown JSON fields are dropped; no body limit found; the store is queried before the executor runs. | Body cap in middleware; strict schema on the raw JSON and the grant check in the gate. |
| A push configuration inside `SendMessage` is accepted and ignored, or stored if a push store exists. No URL screening. | The gate rejects any request that carries one. No push store is configured. |
| All headers, including `Authorization`, are placed in the call context, which is logged at DEBUG, as are request bodies and tasks. | Custom context builder that keeps only the `A2A-Version` header. Raising log levels to WARNING is **not enough**: the library logs exceptions, with their text, at ERROR. The `a2a`, `sqlalchemy`, database driver and SSE loggers are switched off; error records from `uvicorn.error` and `asyncio` lose their text and traceback. |
| Parameters are also accepted under protobuf field names (`task_id`, `message_id`, `task_push_notification_config`), so blocking only `taskId` can be bypassed. | The gate allows only the exact camelCase names, at every level. |
| `DatabaseTaskStore` through the unversioned adapter ignores the expected version: last writer wins. | Use `VersionedDatabaseTaskStore` (compare-and-swap). |
| `UnauthenticatedUser.user_name` is `''`, one shared owner bucket. | Middleware rejects unauthenticated requests and the owner resolver raises on an empty or unverified owner. |
| The library writes some final states itself: `FAILED` after a fault, `CANCELED` on cancel. The executor is not asked first. | The outcome audit sits in the task store's `save()`, which every write passes through (§10). |
| A new task is saved in the background while the executor is already running. If that save fails, the work goes on and a retry starts a second run. | The executor runs no skill until it can read its task back from the store. |
| A `CancelledError` raised inside a skill ends the run without any final state. | The executor re-raises it only when its own task is being cancelled; otherwise the task is `FAILED`. |

The audit rule depends on the first two behaviours. An upgrade that changes either can break it without an error.

`contextId` is caller-chosen. Draft and cache keys never use it; they use our task id and owner.

## 4. API

### 4.1 Agent Card

`GET /.well-known/agent-card.json` (public): name, version, one JSON-RPC interface, the OAuth security scheme,
`capabilities {streaming: true, pushNotifications: false, extendedAgentCard: false}`, the skills. It states that data
is synthetic, that results are research output and not diagnosis or dosing advice, and that a report stays FHIR
`preliminary` permanently. It names no patient, internal URL or model path.

### 4.2 Skills

Input is exactly one structured data part. Text, `url` and `raw` parts, unknown fields and bodies over 16 KB are
rejected.

```json
{"skill": "forecast", "patient": "gp-<pseudonym>"}
{"skill": "glucose-report", "patient": "gp-<pseudonym>", "hours": 24}
```

`hours` is 1..72. The report's content is fixed server-side (§7).

| Skill | Review | Scope | Result artifact |
|---|---|---|---|
| `forecast` | no | `forecast:run` | FHIR Bundle plus a fixed text summary |
| `glucose-report` | **yes** | `report:request` | FHIR Bundle with a `DiagnosticReport` |
| `recent-alerts` | no | `alerts:read` | **blocked** on ALERTS_API_SECURITY.md §3.1; not designed here |

### 4.3 Data rules for both skills

- **As-of anchor:** the window ends at request time. The latest reading must be no older than 15 minutes (the limit
  `/predict` already uses), else `FAILED: stale_data`. The gate is never loosened for demos: the synthetic replay
  writes readings re-timed to the present.
- **Times are UTC.** Synthetic data is generated in UTC. Reports do not use time-of-day or day/night wording until the
  ingest path records each source's offset (today naive local times are stored as UTC).
- **Population:** the registry records each synthetic patient's population. `forecast` runs only for patients marked as
  the model's population (type 1 diabetes on automated insulin delivery), checked before any data call.
- **Complete data:** the facade returns the **oldest** readings first, 100 per page by default (maximum 1000). Report
  data is fetched with explicit `ge` and `le` instants, following `next` until the count equals `Bundle.total`, else
  `FAILED: incomplete_data`. A new reading arriving mid-fetch is excluded by the fixed `le`.

### 4.4 `forecast`

- Calls `POST /fhir/Patient/{id}/$forecast` with no body, so the facade supplies readings and computes the trend
  features (`fhir_forecast`). It does not use `/predict`.
- **Facade changes required first:** `$forecast` lacks both guards `/predict` has: staleness and quantile order
  (p10 ≤ median ≤ p90). Add both.
- **Refusals carry a reason code:** a refused `$forecast` names `stale-data`, `incomplete-data` or `implausible-data`
  under the `urn:glucopulse:tag` system in `issue.details.coding`. Callers use that and never read `diagnostics`.
- **Traceability:** the Bundle must record the input window: `Provenance.entity` (role `source`) or
  `Observation.derivedFrom`. The summary states the time of the last input reading.
- **Valid references:** today entries use `fullUrl: urn:uuid:<id>` while references say `Observation/<id>` and
  `Device/<id>`, so they do not resolve inside the Bundle. Fix, and test resolution plus R4 validation.
- **Cannot pass for a measurement:** forecasts share the real CGM LOINC code. They carry the local `model-forecast`
  tag and, for synthetic patients, the standard `HTEST` label. The standard AI label (AIAST) is not used: HAPI 7.4
  rejects it as unknown (measured earlier, noted in `fhir_mapping.py`). An outside receiver may not recognise the local
  tag; this gap is open.
- The summary states: research forecast, trained on type 1 diabetes patients on automated insulin delivery, patient
  encoded as unknown, insulin and carbohydrate inputs absent, not for dosing.

### 4.5 `glucose-report` result

A self-contained Bundle: `DiagnosticReport`, the cited `Observation`s, `Provenance`.

- `status: preliminary` permanently (never `final`), a `code` (required in R4; chosen and validated at build time),
  pseudonymous `subject`, `effectivePeriod` of the data, `issued` = release time, `result` references that resolve
  inside the Bundle, `conclusion` = approved sentences.
- `Provenance`: author = the report rules (as a `Device`, with version), verifier = the reviewer from their token,
  with decision time.
- Fixed text computed by code: data window, "as of" time, reading count, gaps, limitations.
- `meta.security = HTEST`.
- Cited readings are not relabelled as laboratory results in the report Bundle.

### 4.6 Task states

| Situation | State | What the caller can see |
|---|---|---|
| Accepted | `SUBMITTED` | task id |
| Running, or awaiting a reviewer | `WORKING` | fixed message: "running" or "awaiting clinician review" |
| Approved (or an edit that was then approved) | `COMPLETED` | the artifact |
| Reviewer rejects | `REJECTED` | fixed message; no draft, no comment |
| Stale or incomplete data, nothing grounded, internal error | `FAILED` | fixed code |
| Not reviewed in time, or data too old at approval | `FAILED` | `review_expired` |
| Caller cancels | `CANCELED` | review item withdrawn |

- **Approval age limit:** approval is refused if the data window ended more than 24 hours earlier (§11).
- **After a rejection,** new report requests for the same (client, patient) wait 24 hours.
- **No draft before release:** drafts live only in the review store. No draft text goes into history, status, metadata, stream events, errors or logs. History holds the caller's message
  and fixed strings only.
- No `INPUT_REQUIRED` or `AUTH_REQUIRED`. Terminal tasks accept nothing.

### 4.7 Release, cancel, expiry

One **release worker** inside the A2A server is the only writer of a report task's final state.

1. It reads the decision and the task, and requires: task `WORKING`, review item open, decision unused, hash matching,
   age limits met.
2. It writes the final state with the stored owner and a compare-and-swap on the task version. The loser of a race
   re-reads and does nothing.
3. `CancelTask` withdraws the review item and writes `CANCELED` through the same compare-and-swap path. It does not
   depend on `AgentExecutor.cancel`, which the library does not call for a task it no longer holds in memory.
4. Expiry and restart recovery use the same path.
5. A release written outside the executor may not reach an open stream. The client polls `GetTask`; a streaming test
   must show what a subscriber actually receives.

### 4.8 Operations

| Operation | Supported | Rule |
|---|---|---|
| `SendMessage`, `SendStreamingMessage` | yes | no `taskId`, no push config; same (owner, `messageId`, content) returns the same task; same id with other content is rejected |
| `GetTask`, `ListTasks`, `CancelTask`, `SubscribeToTask` | yes | owner only; another owner's task and a missing task give the same not-found error |
| Push notification config operations | no | not-supported error |
| `GetExtendedAgentCard` | no | not declared |

## 5. Authentication and authorization

### 5.1 Caller to A2A server

- OAuth 2.0 client credentials, RS256/ES256 through JWKS, `aud` = the A2A server URL, lifetime ≤ 15 min. A local dev
  mode (HS256) binds to localhost only, as in `agents/public_mcp`.
- **Grants live on the server:** `client_id → {patients from the synthetic registry, skills}`. A token scope can narrow
  a grant, never widen it.
- A patient outside the grant and a patient that does not exist give the same not-found answer, decided in the gate
  before any data or task query.
- **Task owner** = verified `client_id`. Patient and skill are fixed when the task is created.

### 5.2 A2A server to facade

- **One facade token per task, for one patient:** `patient/Observation.read` plus a `patient` claim, ≤ 15 min, with
  claims identifying the task and the calling client. `sub` is `a2a-task:<task id>`: the facade audit already records
  `sub` and the client id, so it joins to the A2A audit without a facade change. Never logged.
- **Separate token issuer (decided).** A service that holds the signing key **and its own list of which patients the
  A2A server may request**; moving the key alone would gain nothing. The facade verifies the issuer's public keys and
  accepts patient tokens only from the A2A server's client id (a new check: `authenticate` has no client allow-list).
  A test proves the hospital client cannot obtain a facade token.
- **Departure from a locked rule:** this is a new auth system, against the clinical agent's "reuse, don't rebuild"
  rule, chosen for real separation over reusing the shared secret.
- The facade accepts one issuer. The new issuer is used by a facade deployment for A2A; other facade clients are not
  switched in v1.
- Limit: a compromised A2A server can still read the patients the issuer allows it.
- **Not this:** the current `agents/mcp_server` holds one token for the life of the process, and the facade rejects
  tokens whose lifetime exceeds its maximum (900 s by default).

### 5.3 Reviewer

- Separate principal with `review:decide`, on a separate internal interface. A2A client credentials can never hold it.
- **What is approved is what is released.** When the draft is stored, the server builds the complete artifact (text,
  references, cited resource values, patient, period, task id, owner) and hashes those bytes. The reviewer sees that
  artifact and sends back its hash. The release worker publishes those bytes, adding only the decision fields (reviewer,
  decision time, `issued`) in places the hash definition excludes.
- A reviewer may remove lines, not write them. An edit creates a new version rebuilt from the **stored data
  snapshot** (no new facade token) and needs its own approval.
- Reviewer identity comes from the token. The current `submit_review_decision` takes `reviewer` and `finding` as free
  arguments and stores finding text in the audit log; it is not reused as it is.
- One decision per item. Decisions on withdrawn or expired items are refused.

## 6. Storage

| Store | Holds | Rule |
|---|---|---|
| Task store (`VersionedDatabaseTaskStore`) | tasks, owner, fixed strings, released artifacts | own DB role; no access to `cgm_readings` |
| Dedup table | owner, `messageId`, content hash, task id | unique on (owner, `messageId`) |
| Review store | drafts, artifact bytes and hash, data snapshot, removed lines, decisions | caller paths cannot read it; the executor may insert; the release worker may read and mark used |
| Grants and synthetic registry | client → patients, skills; patient → population | admin-only changes, audited |

If the database cannot take a final state, the task stays `WORKING` until it is canceled or the server restarts.

Tasks survive restarts. A task that was mid-run with no stored draft is set `FAILED`, never re-run. A task with a stored
draft stays `WORKING`.

## 7. Report content

No language model. Code reads the complete data window (§4.3) and writes a fixed set of lines from templates:

- latest reading, with its UTC time;
- minimum, maximum and mean over the window;
- share of readings below 70 and above 180 mg/dL;
- reading count, expected count and gaps.

Rules:

1. Every value is computed from the stored data snapshot, in mg/dL, and each line cites the readings it came from (or,
   for statistics, states the window and count).
2. The thresholds are fixed in code and printed in the report.
3. No advice, diagnosis or interpretation text. No forecast output and no alert-rule result (different validation
   populations).
4. The reviewer sees the artifact, each cited value beside its line, and flags such as large gaps.

**Departure from a locked rule:** reports do not reuse `ClinicalFinding`, `ask()` or `ground_finding`. The existing
checks cannot protect numbers (`citation.py` kept "180 mg/dL" citing a retrieved resource; `triage/grounding.py`
accepted "180 mg/dL" and "112 mmol/L" against a reading of 112 mg/dL, tested 2026-11-28).

Adding a model later is a new design: it needs a stated job a rule cannot do, a checker binding every value, unit and
time to a named field of a retrieved resource, and a fresh privacy decision.

## 8. Threat model (STRIDE)

| Threat | Example | Control | Test |
|---|---|---|---|
| Spoofing | forged, expired or wrong-audience token | signature, `iss`, `aud`, `exp`, pinned algorithm | per-audience JWKS tests; `alg: none` and HS/RS confusion rejected |
| Spoofing | unauthenticated call reaches the handler | middleware 401; resolver raises on empty owner | every operation without a token: 401, no store query |
| Tampering | request for patient B | patient only from the data part, checked in the gate; text parts rejected | ungranted and injected requests refused |
| Tampering | report code fetches patient B | per-task patient token | request for B with the task token: facade 403 |
| Tampering | follow-up message swaps patient or re-runs | `taskId` rejected | pending task unchanged, one review item |
| Tampering | released artifact differs from approved one | hash over the whole artifact | altered reference, value, period or owner refused |
| Tampering | cancel races approval | compare-and-swap | concurrent test: one final state, consistent with the review item |
| Tampering | wrong number or unit | code computes and renders values | rendered values equal the snapshot, in mg/dL |
| Repudiation | "I never requested that" | audit with client, task, skill, pseudonym, outcome | one entry per operation, decision, release, expiry |
| Information disclosure | another caller's task | owner-scoped store, same not-found | A cannot get, list, cancel, subscribe to or dedup into B's task |
| Information disclosure | draft in an error or log | catch-all, fixed codes, silenced loggers | force an error holding a marker; marker appears nowhere |
| Information disclosure | caller token in logs | header filter | token absent from DEBUG-level capture |
| Information disclosure | patient enumeration | gate first, same answer | unknown and ungranted look alike |
| SSRF | webhook URL to an internal address | push refused in the gate | inline and explicit configs refused, no outbound request |
| Denial of service | task flood, huge body, reviewer flood | body cap; rate limit; open-task cap; one open report per (client, patient); cooldown; timeouts | limit tests |
| Elevation of privilege | caller token on facade or review interface; caller gets its own facade token | distinct audiences; secret or issuer key the caller never holds (§5.2) | each refused |
| Replay | same message resent, also concurrently | atomic dedup | one task, one run, one review item |

## 9. Privacy and data rules

- A **synthetic registry** lists the patients v1 may serve, written by `scripts/synthetic_patients.py` with their
  data. Grants can only reference it. The facade labels their resources `HTEST`; the loader accepts only `synth-` ids,
  so AZT1D or CGMacros records cannot be labelled that way.
- No readings go to a model provider in v1. Real or research-subject data needs a separate decision: licence terms, and
  a Business Associate Agreement for real patients.
- Released artifacts, snapshots and drafts are kept 30 days.
- Wording stays "implements technical safeguards", never "HIPAA compliant".

## 10. Audit, tests, build order

**Audit.** Never values or text. Records: operation, client, task id, skill, pseudonym, outcome, and for decisions the
artifact hash and decision.
- The Postgres table allows only `success`, `denied`, `error` as outcome, and a failed insert is only printed. So
  today's approve/reject entries are missing from that sink. The new record uses an allowed outcome plus a decision
  field, needs a migration, and decisions and releases **fail** if the audit write fails.
- Each service writes its own named chain (the chain head is per process), linked by task id.
- **Outcomes: audit, then save, then correct** (decided). The `task_finished` row is written before the state is saved.
  If the save fails, a row with state `unsaved` follows, meaning the row before it never reached the database. A
  restart that finds the task unfinished adds `interrupted`. **A task's outcome is its last `task_finished` row.**
  Saving first was rejected: a process stopping between the two steps would leave a result with no record.
- A result is never saved without its row. A failure or a cancel is still saved if the audit cannot be written.
- Rate-limited requests (429) get no row, so a flood cannot fill the audit through them.

**Tests first,** with a real `a2a-sdk` client over HTTP, since in-process tests missed the 2026-11-28 review bug.

**Build order.** Each step ends with something demonstrable.
1. **Facade prerequisites:** staleness and quantile checks on `$forecast`; input provenance; resolvable references;
   a reading store that sees new patients without a restart; synthetic generator and registry, re-timed to now. Merge
   the `idempotency_key` fix.
2. **Front door:** auth, gate, versioned store, library overrides (§3.1), audit, facade token signing (§5.2), Agent
   Card.
3. **`forecast`** end to end with the simulated hospital agent. First demonstrable A2A result.
4. **`glucose-report`:** report rules, review store, reviewer command, release worker.
5. **Later:** a scheduled trigger using the same API with its own client and grant; alerts after
   ALERTS_API_SECURITY.md §3.1.

## 11. Decisions

| Date | Decision | Chosen | By |
|---|---|---|---|
| 2026-11-28 | Report writer | fixed rules and code, no language model | owner |
| 2026-11-28 | Facade tokens | separate token issuer (new auth system) | owner |
| 2026-11-28 | Build | step 1 approved; stop for review before step 2 | owner |
| 2026-11-29 | Build | step 2 approved | owner |
| 2026-11-29 | Human review of reports | kept, although no model writes them | owner |
| 2026-11-29 | Reviewer tool | command line | owner |
| 2026-11-29 | Approval age limit and review expiry | 24 hours | owner |
| 2026-11-29 | Retention | 30 days | owner |
| 2026-11-29 | Rejected report | ends `REJECTED`, although the spec describes that state as the agent declining | owner |
| 2026-11-29 | Outcome audit order | audit first, then save, plus a correcting row if the save fails | owner |

## 12. Review record (2026-11-28)

Two automated reviews (ECC security reviewer, ECC healthcare reviewer): 12 and 10 findings. Both read the code; the
security review also ran probes against `a2a-sdk` 1.3.1. All findings are addressed above; none rejected.

Re-checked by us against source or by test: exception text returned to callers; follow-up and resend handling; inline
push config; headers in the call context; unversioned store; unknown fields; audit outcome constraint; both grounding
checks; oldest-first paging; missing quantile check; missing data marking.
Taken from the reviewers without re-running: cross-owner access held up in their probes; behaviour after restart
(reading only, theirs and ours); bundle and `DiagnosticReport` validation points.
