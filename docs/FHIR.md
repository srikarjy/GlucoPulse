# FHIR R4 and EHR integration

## Resource mapping

| GlucoPulse | FHIR R4 | Notes |
|---|---|---|
| CGM reading | `Observation` | LOINC `99504-3` (Glucose [Mass/volume] in Interstitial fluid), UCUM `mg/dL`, category `laboratory`. Id is deterministic (patient + timestamp) so re-export upserts |
| Patient | `Patient` | HMAC pseudonym id only, `meta.security` = `PSEUDED`. No name/DOB/address (the dataset has none) |
| T+30 / T+60 forecast | `Observation` | `status: preliminary`, same LOINC code, `effectiveDateTime` in the future, tag `urn:glucopulse:tag#model-forecast`, 80% interval as two `component`s, `note` disclaimer. Id keyed on target time so re-forecasting overwrites |
| Model | `Device` | version-keyed |
| Forecast lineage | `Provenance` | targets the forecast Observations, agent = the Device |
| Access trail | `AuditEvent` | mapped from the hash-chained audit log |
| Server description | `CapabilityStatement`, SMART `smart-configuration` | |

Inbound mmol/L is converted (×18.016); other units, other codes and anything tagged as a forecast are skipped, never coerced. Readings outside 40–400 mg/dL (the G6 reporting range, same bound as the DLQ policy) cause a 422, not a silent clamp. Gaps in the 5-minute grid break the history: only the trailing contiguous run (≥ 6 points) is used.

> **Tag note.** HL7's `AIAST` code is the better tag, but HAPI 7.4's bundled terminology rejects it as unknown (found when validating), so a local code is used. Inbound `AIAST` is still treated as a forecast.

## Endpoints (`/fhir`)

| | |
|---|---|
| `GET /metadata` | CapabilityStatement (public) |
| `GET /.well-known/smart-configuration` | SMART discovery (public) |
| `GET /Patient/{id}` | needs `*/Patient.read` |
| `GET /Observation?patient=&date=ge..&date=le..&_count=&_page=` | needs `*/Observation.read`; `patient` required |
| `POST /Patient/{id}/$forecast` | body: Bundle of CGM Observations (or empty to use the store). Returns forecast Observations + Device + Provenance |
| `GET /AuditEvent?patient=&_count=` | needs `*/AuditEvent.read`; patients limited to their own |

Errors are `OperationOutcome`. Send `X-Purpose-Of-Use: TREAT` (etc.) to have it recorded in the audit trail.

### `$forecast` refusals and traceability

- **Fresh data only.** The latest reading must be at most 15 minutes old and not dated in the future, whether the
  readings come from the store or the request body; otherwise 422. Historical data cannot be forecast.
- **Sane intervals only.** A non-finite value, or an interval where lower ≤ median ≤ upper does not hold, returns 500
  and no forecast.
- **Inputs recorded.** `Provenance.entity` (role `source`) states how many readings were used and their time window.
- **References resolve.** Bundle entries use `<GLUCOPULSE_PUBLIC_URL>/fhir/<Type>/<id>` as `fullUrl`.

### Synthetic patients

```bash
.venv/bin/python -m scripts.synthetic_patients --out <dir>   # timestamp,glucose CSVs ending now + registry.json
```

With `GLUCOPULSE_SYNTHETIC_REGISTRY=<dir>/registry.json`, the facade labels those patients' resources `HTEST`
(test data). Only `synth-` ids are accepted. Load the CSVs with `producer/replay_sensor.py --source csv`; they are
older than the forecast limit after 15 minutes, so generate again before a demo. The registry is read at startup.

## EHR round trip (`ehr/sync.py`)

```
EHR FHIR server → Observation search (LOINC 99504-3, paged)
   → pseudonymize patient id (HMAC) → POST /fhir/Patient/{pseudo}/$forecast
   → map pseudonym back → transaction Bundle of PUTs into the EHR
```

GlucoPulse never sees the EHR's patient id. Write-back is idempotent: 3 syncs of the same readings leave 2 forecast Observations.

```bash
python -m venv .venv && .venv/bin/pip install -r serving/requirements.txt httpx pytest "fhir.resources>=8"
docker compose up -d hapi-fhir           # local stand-in EHR, synthetic data only
.venv/bin/python -m ehr.sync --ehr http://localhost:8090/fhir --patient <id> \
    --glucopulse https://localhost:8443 --token <bearer>
```

The EHR's latest reading must be recent (see above).

Verified against HAPI FHIR 7.4.0 (request validation on). **Not verified** against Epic/Cerner sandboxes; those need a registered client and SMART backend-services JWT auth, which `ehr/sync.py` does not implement (it takes a pre-issued bearer token).

## Tests

```bash
.venv/bin/pytest tests/healthcare -q     # HAPI tests skip if HAPI is down
```
