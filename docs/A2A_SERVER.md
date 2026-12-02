# A2A server: running it

Design and reasons: [A2A_DESIGN.md](A2A_DESIGN.md). The server signs callers in, checks requests, tracks tasks and
audits them (build step 2). It has one skill, **`forecast`** (step 3). `glucose-report` is step 4 and not built.

## Setup

```bash
python3.12 -m venv .venv-a2a
.venv-a2a/bin/pip install -r agents/a2a/requirements-dev.txt
.venv-a2a/bin/pytest tests/a2a_server -q
```

The same tests run against Postgres with `A2A_TEST_PG_URL=postgresql+asyncpg://...`. **Use a throwaway database:**
the tests drop the A2A tables.

## Keep these apart

The signing key can name any patient. These steps keep a taken-over A2A server away from it:

- Run the token issuer as its **own OS user or container**. File permissions mean nothing between processes of one
  user.
- Keep the key **outside the repository**, mode 0600 (`umask 077`). The issuer refuses to start if others can read it.
- Give each service its **own audit directory**. The facade's audit holds patient pseudonyms.
- The grant builder alone needs `GLUCOPULSE_PSEUDONYM_KEY`. Pass it on that command; do not export it. The A2A server
  refuses to start while it is set.
- Set `GLUCOPULSE_ONLY_PATIENTS` on the facade that serves the A2A server (below). With it, even a stolen key reaches
  only the listed patients.

## Grants

An administrator builds the grant file from the synthetic registry (docs/FHIR.md). Only `synth-` patients can appear.

```bash
GLUCOPULSE_PSEUDONYM_KEY=... .venv-a2a/bin/python -m agents.a2a.grants --registry <dir>/registry.json --client hospital-agent \
    --patients synth-001 --skills forecast --out grants.json --issuer-out issuer-patients.json
```

Keep the two output files writable by the administrator only. Changes to them are not audited yet.

## A2A server

| Variable | Meaning |
|---|---|
| `GLUCOPULSE_A2A_AUTH_MODE` | `jwks` or `dev`. No default. `dev` binds to localhost only |
| `GLUCOPULSE_A2A_PUBLIC_URL` | this server's URL and the token audience (default `http://127.0.0.1:8780`) |
| `GLUCOPULSE_A2A_ISSUER`, `GLUCOPULSE_A2A_JWKS_URL` | identity provider (`jwks` mode) |
| `GLUCOPULSE_A2A_TOKEN_URL` | provider's token endpoint, shown in the Agent Card |
| `GLUCOPULSE_A2A_DEV_SECRET` | at least 32 characters (`dev` mode) |
| `GLUCOPULSE_A2A_GRANTS` | grant file |
| `GLUCOPULSE_A2A_DB_URL` | e.g. `postgresql+asyncpg://glucopulse_a2a:<password>@host/glucopulse` |
| `GLUCOPULSE_A2A_AUDIT_PATH` | default `audit/a2a-audit.jsonl` |
| `GLUCOPULSE_A2A_HOST`, `GLUCOPULSE_A2A_PORT` | default `127.0.0.1:8780` |

```bash
.venv-a2a/bin/python -m agents.a2a.app
.venv-a2a/bin/python -m agents.a2a.auth hospital-agent "forecast:run"     # a token, dev mode only
```

On Postgres, `timescaledb/init/010_a2a.sql` creates the role `glucopulse_a2a` and its schema; set its password out of
band. Init scripts run only on a new database volume, so apply the file by hand to an existing one.

## Forecast

Set all three on the A2A server, or none. With none it offers no skill and refuses every `SendMessage`.

| Variable | Meaning |
|---|---|
| `GLUCOPULSE_A2A_FACADE_URL` | the FHIR facade: https, or http on localhost |
| `GLUCOPULSE_A2A_TOKEN_ISSUER_URL` | the token issuer: same rule |
| `GLUCOPULSE_A2A_TOKEN_ISSUER_SECRET` | the secret shared with the issuer, at least 32 characters |

The facade needs a reading store (`PG_HOST` and the database settings), `GLUCOPULSE_SYNTHETIC_REGISTRY`,
`GLUCOPULSE_PSEUDONYM_KEY` (the one the grants were built with) and the settings under Token issuer. A result that is
not marked as synthetic test data is not passed on, and the latest reading must be at most 15 minutes old. Make fresh
readings with `python -m scripts.synthetic_patients --out <dir>` and load them into `cgm_readings`.

The simulated hospital agent asks through the official A2A client:

```bash
HOSPITAL_AGENT_TOKEN=<token> .venv-a2a/bin/python -m agents.hospital_sim.client gp-<pseudonym>
```

A failed forecast carries one code:

| Code | Cause |
|---|---|
| `unsupported_population` | the patient is not in the model's population; nothing was requested |
| `stale_data` | the latest reading is older than 15 minutes or dated in the future |
| `incomplete_data` | too few consecutive readings, readings outside 40 to 400 mg/dL, or none held for the patient |
| `upstream_unavailable` | the token issuer or facade did not answer, or the issuer refused (its audit says why) |
| `internal_error` | an answer that should not happen, including a result that fails the checks |

## Token issuer

A separate process that holds the signing key and its own patient list.

```bash
# as the issuer's own user
(umask 077; openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:2048 -out /srv/glucopulse-issuer/issuer.pem)
GLUCOPULSE_ISSUER_URL=http://127.0.0.1:8781 GLUCOPULSE_ISSUER_KEY_FILE=/srv/glucopulse-issuer/issuer.pem \
GLUCOPULSE_ISSUER_CLIENT_SECRET=<32+ characters, shared with the A2A server only> \
GLUCOPULSE_ISSUER_PATIENTS=issuer-patients.json .venv-a2a/bin/python -m agents.token_issuer.app
```

The facade deployment that serves the A2A server then needs:

```
GLUCOPULSE_AUTH_MODE=jwks
GLUCOPULSE_ISSUER=http://127.0.0.1:8781
GLUCOPULSE_JWKS_URL=http://127.0.0.1:8781/jwks.json
GLUCOPULSE_PATIENT_TOKEN_CLIENTS=glucopulse-a2a
GLUCOPULSE_ONLY_PATIENTS=/etc/glucopulse/facade-patients.json
```

The last file has the same form as `issuer-patients.json`: start from a copy. It must list synthetic patients only,
be writable by the administrator alone, and not be writable by the issuer or the A2A server.

That facade then accepts only this issuer, so other facade clients need their own deployment.
`GLUCOPULSE_ISSUER` is also what the facade publishes as its SMART issuer.

## Reading the audit

A task's outcome is its **last** `task_finished` row. The row is written before the state is saved. If the save then
fails, a row with state `unsaved` follows: the row before it never reached the database. A restart that finds the task
unfinished adds `interrupted`. A result is never saved without its row; a failure or a cancel is still saved if the
audit cannot be written.

## Limits

- If the database cannot take a task's final state, the task stays `WORKING` and holds an open-task slot until it is
  canceled or the server restarts.
- A resent message returns the task as it is at that moment, even if the caller asked to wait or to stream.
- The provider's keys are trusted for 5 minutes. If the provider is unreachable when they expire, nobody can log in.
  While a fetch is running, tokens whose key is not cached get 401; a retry works once it ends. A new key can take 30
  seconds to be picked up.
- The facade's own key lookup (jwks mode) still waits up to 30 seconds on a slow provider and queues requests behind
  it.
- Rate-limited requests (HTTP 429) get no audit row, so a flood cannot fill the disk through them.
- Removing a grant stops new requests. Results already produced stay readable by the caller that owns the task.
- The issuer cannot check the task id or caller name the A2A server sends it; it enforces only its patient list.
- **One instance only.** At startup, unfinished tasks are marked `FAILED: interrupted`; a second instance would do
  that to the first one's running tasks.
- Rate limits and the open-task cap are held in memory and reset on restart.
- Audit goes to files, one per service. The Postgres audit sink waits for the step 4 migration.
- Plain HTTP: put TLS in front before anything but localhost.
- Not in `docker-compose.yml`. No retention job yet.
- The facade's web access log records request paths, which name the patient pseudonym. Keep that log as private as
  its audit.
- The forecast skill trusts the facade for the numbers. It checks labels, patient, status and times, not values.
- Tried end to end on one machine with synthetic readings and dev-mode caller tokens. Not tried against a real
  identity provider or over TLS.
- Logging: the `a2a`, `sqlalchemy`, database driver, HTTP client and SSE loggers are switched off, because they
  record request content, patient ids and exception text. Use the audit log and task states to see what happened.
