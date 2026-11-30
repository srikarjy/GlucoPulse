"""
FastAPI inference endpoint for GlucoPulse TFT model.

Two serving paths, chosen by how much history the request provides:

- Full 24-step (2h) history -> the ONNX (INT8) model. Fast, light runtime
  dependency (onnxruntime only).
- Shorter history -> the PyTorch checkpoint directly. pytorch_forecasting's
  TFT uses torch.nn.utils.rnn.pack_padded_sequence internally for variable-
  length encoder sequences, which does not survive ONNX export (Python-level
  branches on tensor values get baked in as trace-time constants -- this is
  a library/ONNX incompatibility, not something a local patch fixes safely).
  The checkpoint path handles variable encoder_lengths natively, so it's the
  only correct way to serve genuinely-short history rather than the
  ONNX path's zero-padding-read-as-real-history degradation.

Both paths return T+30 and T+60 minute predictions with 80% prediction
intervals.
"""

import hashlib
import json
import os
import uuid
from datetime import timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field
from pytorch_forecasting import TemporalFusionTransformer

from serving.healthcare.audit import AuditLogger
from serving.healthcare.security import auth_enabled, authenticate

app = FastAPI(title="GlucoPulse Inference API", version="1.1.0")

MODEL_PATH = Path(__file__).parent.parent / "model" / "artifacts" / "tft.onnx"
CHECKPOINT_PATH = Path(__file__).parent.parent / "model" / "artifacts" / "tft.ckpt"
SCALERS_PATH = Path(__file__).parent.parent / "model" / "artifacts" / "scalers.json"
FULL_HISTORY_STEPS = 24  # 2h at 5-min intervals
DECODER_STEPS = 12  # 60 min ahead, 5-min steps -- also train.py's MAX_PREDICTION_LENGTH
STALE_AFTER = timedelta(minutes=15)  # ~3x the 5-min grid; older history isn't a genuine forecast
PREDICT_DISCLAIMER = (
    "Research forecasting model. Not a medical device and not clinically "
    "validated; not for diagnosis or treatment decisions.")

_model_version: Optional[str] = None


def model_version() -> str:
    """Short content hash of whichever artifact is actually loaded, so a
    bad prediction can be traced back to the model that produced it instead
    of a hardcoded label that drifts from reality the moment the artifact
    is retrained."""
    global _model_version
    if _model_version is None:
        path = MODEL_PATH if MODEL_PATH.exists() else CHECKPOINT_PATH
        _model_version = hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.exists() else "unknown"
    return _model_version

# Feature columns in the order expected by the model (matches
# training_dataset.pkl's `reals`: pytorch_forecasting auto-prepends
# "encoder_length" whenever min_encoder_length < max_encoder_length -- see
# train.py's MIN_ENCODER_LENGTH -- then known_reals, then unknown_reals).
# encoder_length isn't a per-timestep reading; it's a constant per-request
# value (same in every encoder and decoder row) so the model can condition
# on how much real history it was given -- see _encoder_length_feature.
ENCODER_CONT_FEATURES = [
    "encoder_length", "hour", "day_of_week", "glucose_value", "delta",
    "rolling_mean_15", "rolling_std_15", "rolling_mean_60", "rolling_std_60",
    "has_prior_bolus", "time_since_last_bolus_min",
    "has_prior_carb", "time_since_last_carb_min"
]

with open(SCALERS_PATH) as f:
    SCALERS = json.load(f)


def scale_feature(name: str, value: float) -> float:
    """Apply the same per-feature StandardScaler the TimeSeriesDataSet used
    during training ((value - mean) / scale). Every continuous feature is
    scaled this way except glucose_value -- it's the target and training
    used target_normalizer=None, so it stays raw mg/dL. Feeding raw values
    for the other 11 features (the bug this fixes) silently mismatches
    what the model was trained on -- not caught by ONNX parity checks since
    those replay real, already-scaled training samples."""
    scaler = SCALERS.get(name)
    if scaler and scaler.get("mean") and scaler.get("scale"):
        mean, scale = scaler["mean"][0], scaler["scale"][0]
        if scale != 0:
            return (value - mean) / scale
    return value

# Patient ID encoding (from training)
PATIENT_ID_MAP = {
    '10': 1, '11': 2, '12': 3, '13': 4, '14': 5, '15': 6, '16': 7, '17': 8, '18': 9, '19': 10,
    '2': 11, '20': 12, '22': 13, '23': 14, '24': 15, '3': 16, '6': 17, '7': 18
}


class GlucoseReading(BaseModel):
    """Single glucose reading with covariates."""
    timestamp: str = Field(..., description="ISO format timestamp (e.g., '2024-01-15T10:00:00Z')")
    glucose_value: float = Field(..., ge=40, le=400, description="CGM glucose in mg/dL")
    delta: Optional[float] = Field(None, description="Glucose change from previous reading")
    rolling_mean_15: Optional[float] = None
    rolling_std_15: Optional[float] = None
    rolling_mean_60: Optional[float] = None
    rolling_std_60: Optional[float] = None
    has_prior_bolus: Optional[bool] = False
    time_since_last_bolus_min: Optional[float] = -1.0
    has_prior_carb: Optional[bool] = False
    time_since_last_carb_min: Optional[float] = -1.0


class InferenceRequest(BaseModel):
    """Request for glucose prediction."""
    patient_id: str = Field(..., description="Patient ID (string)")
    readings: list[GlucoseReading] = Field(
        ..., min_length=6, max_length=24,
        description=(
            "Recent glucose readings, oldest first (6-24 = 30 min to 2h at "
            "5-min intervals). 6 is the model's trained minimum "
            "(train.py's MIN_ENCODER_LENGTH) -- fewer would be extrapolating "
            "into a regime the model never saw rather than a genuine prediction."
        ),
    )


class PredictionResponse(BaseModel):
    """Response with glucose predictions."""
    patient_id: str
    prediction_time: str
    model_version: str
    disclaimer: str
    t30_min: dict
    t60_min: dict


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


_session: Optional[ort.InferenceSession] = None
_torch_model: Optional[TemporalFusionTransformer] = None


def get_session() -> ort.InferenceSession:
    global _session
    if _session is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=503, detail="Model not found. Run export first.")
        _session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    return _session


def get_torch_model() -> TemporalFusionTransformer:
    """Loaded lazily -- only requests with < 24 readings need it, so the
    common case (full history, ONNX) never pays this cost."""
    global _torch_model
    if _torch_model is None:
        if not CHECKPOINT_PATH.exists():
            raise HTTPException(status_code=503, detail="Checkpoint not found for short-history fallback.")
        _torch_model = TemporalFusionTransformer.load_from_checkpoint(str(CHECKPOINT_PATH), map_location="cpu")
        _torch_model.eval()
    return _torch_model


def encode_patient_id(patient_id: str) -> int:
    """Encode patient ID to categorical index."""
    return PATIENT_ID_MAP.get(patient_id, 0)  # 0 = unknown/NaN


def _encoder_length_feature(n_readings: int) -> float:
    """pytorch_forecasting's auto-added "encoder_length" real (see
    ENCODER_CONT_FEATURES) -- confirmed empirically against real training
    batches across encoder_lengths 15-24: value = n_readings/DECODER_STEPS
    - 1 (its StandardScaler is identity, mean=0/scale=1, fit on data already
    in this form -- not a scalers.json lookup). Constant across every
    timestep in both encoder_cont and decoder_cont for a given request."""
    return n_readings / DECODER_STEPS - 1.0


def _encode_reading(reading: GlucoseReading, encoder_length_feature: float) -> list:
    """One encoder timestep's 13 features, in ENCODER_CONT_FEATURES order.
    Every feature except glucose_value must be scaled -- see scale_feature.
    Shared by both serving paths so a fix here can't drift between them the
    way the ONNX and PyTorch paths did before."""
    ts = pd.Timestamp(reading.timestamp)
    return [
        encoder_length_feature,
        scale_feature("hour", float(ts.hour)),
        scale_feature("day_of_week", float(ts.dayofweek)),
        reading.glucose_value,
        scale_feature("delta", reading.delta if reading.delta is not None else 0.0),
        scale_feature("rolling_mean_15", reading.rolling_mean_15 if reading.rolling_mean_15 is not None else reading.glucose_value),
        scale_feature("rolling_std_15", reading.rolling_std_15 if reading.rolling_std_15 is not None else 0.0),
        scale_feature("rolling_mean_60", reading.rolling_mean_60 if reading.rolling_mean_60 is not None else reading.glucose_value),
        scale_feature("rolling_std_60", reading.rolling_std_60 if reading.rolling_std_60 is not None else 0.0),
        scale_feature("has_prior_bolus", 1.0 if reading.has_prior_bolus else 0.0),
        scale_feature("time_since_last_bolus_min", reading.time_since_last_bolus_min if reading.time_since_last_bolus_min is not None else -1.0),
        scale_feature("has_prior_carb", 1.0 if reading.has_prior_carb else 0.0),
        scale_feature("time_since_last_carb_min", reading.time_since_last_carb_min if reading.time_since_last_carb_min is not None else -1.0),
    ]


def _decoder_row(future_time: pd.Timestamp, encoder_length_feature: float) -> list:
    """One decoder timestep: encoder_length (index 0) is constant same as
    the encoder rows; hour/day_of_week (indices 1-2) are known ahead of
    time; the rest stay 0 (the model's decoder pathway only attends to the
    known-reals columns regardless of what's there)."""
    row = [0.0] * len(ENCODER_CONT_FEATURES)
    row[0] = encoder_length_feature
    row[1] = scale_feature("hour", float(future_time.hour))
    row[2] = scale_feature("day_of_week", float(future_time.dayofweek))
    return row


def prepare_inputs_onnx(request: InferenceRequest):
    """Full 24-step history only -- the ONNX graph was traced with
    encoder_lengths=24 baked in as a constant (pytorch_forecasting's
    attention masking reads it as a Python int during tracing), so any
    other length crashes ONNX Runtime's attention broadcast. Callers must
    check n_readings == FULL_HISTORY_STEPS before using this path."""
    n_features = len(ENCODER_CONT_FEATURES)
    elf = _encoder_length_feature(FULL_HISTORY_STEPS)

    encoder_cont = np.zeros((1, FULL_HISTORY_STEPS, n_features), dtype=np.float32)
    encoder_cat = np.zeros((1, FULL_HISTORY_STEPS, 1), dtype=np.int64)
    patient_cat = encode_patient_id(request.patient_id)
    encoder_cat[0, :, 0] = patient_cat

    for i, reading in enumerate(request.readings):
        encoder_cont[0, i, :] = _encode_reading(reading, elf)

    decoder_cont = np.zeros((1, DECODER_STEPS, n_features), dtype=np.float32)
    decoder_cat = np.zeros((1, DECODER_STEPS, 1), dtype=np.int64)
    decoder_cat[0, :, 0] = patient_cat
    last_time = pd.Timestamp(request.readings[-1].timestamp)
    for i in range(DECODER_STEPS):
        decoder_cont[0, i, :] = _decoder_row(last_time + pd.Timedelta(minutes=5 * (i + 1)), elf)

    return {
        "encoder_lengths": np.array([FULL_HISTORY_STEPS], dtype=np.int64),
        "decoder_lengths": np.array([DECODER_STEPS], dtype=np.int64),
        "encoder_cont": encoder_cont,
        "encoder_cat": encoder_cat,
        "decoder_cont": decoder_cont,
        "decoder_cat": decoder_cat,
        # [center, scale] (pytorch_forecasting's actual order). training
        # used target_normalizer=None -> identity: center=0, scale=1.
        "target_scale": np.array([[0.0, 1.0]], dtype=np.float32),
    }


def prepare_inputs_torch(request: InferenceRequest) -> dict:
    """Fewer than 24 readings -- served by the PyTorch checkpoint directly.
    No padding: pytorch_forecasting's own collate_fn (torch.nn.utils.rnn.
    pad_sequence, batch_first=True) only pads when batching multiple
    variable-length samples together; for a single request the encoder
    tensor is exactly as long as the real history, matching what the
    (retrained-for-this) model actually saw during training."""
    n_readings = len(request.readings)
    elf = _encoder_length_feature(n_readings)
    patient_cat = encode_patient_id(request.patient_id)

    encoder_cont = torch.tensor(
        [[_encode_reading(r, elf) for r in request.readings]], dtype=torch.float32
    )
    encoder_cat = torch.full((1, n_readings, 1), patient_cat, dtype=torch.int64)

    last_time = pd.Timestamp(request.readings[-1].timestamp)
    decoder_cont = torch.tensor(
        [[_decoder_row(last_time + pd.Timedelta(minutes=5 * (i + 1)), elf) for i in range(DECODER_STEPS)]],
        dtype=torch.float32,
    )
    decoder_cat = torch.full((1, DECODER_STEPS, 1), patient_cat, dtype=torch.int64)

    return {
        "encoder_lengths": torch.tensor([n_readings], dtype=torch.int64),
        "decoder_lengths": torch.tensor([DECODER_STEPS], dtype=torch.int64),
        "encoder_cont": encoder_cont,
        "encoder_cat": encoder_cat,
        "decoder_cont": decoder_cont,
        "decoder_cat": decoder_cat,
        "target_scale": torch.tensor([[0.0, 1.0]], dtype=torch.float32),
    }


def _check_not_stale(last_time: pd.Timestamp) -> None:
    now = pd.Timestamp.now(tz="UTC")
    last_time = last_time.tz_localize("UTC") if last_time.tzinfo is None else last_time
    age = now - last_time
    if age > STALE_AFTER:
        raise HTTPException(422, detail=(
            f"Latest reading is {age} old (> {STALE_AFTER}); refusing to forecast from stale data."))


def _check_quantile_order(q10: float, median: float, q90: float, horizon_label: str) -> None:
    if not (q10 <= median <= q90):
        raise HTTPException(500, detail=(
            f"Model produced invalid quantile ordering at {horizon_label} "
            f"(p10={q10}, p50={median}, p90={q90}); refusing to return an unsafe forecast."))


_healthcare_audit: Optional[AuditLogger] = None


def _audit_predict(status: int, outcome: str, patient_id: str, req: Request, who,
                   action: str = "predict", path: str = "/predict") -> None:
    if _healthcare_audit is None:
        return
    _healthcare_audit.record(
        actor=who.sub if who else "anonymous",
        client_id=who.client_id if who else None,
        action=action, resource_type="Observation", patient=patient_id,
        outcome=outcome, purpose_of_use="unspecified",
        method="POST", path=path, status=status,
        request_id=req.headers.get("x-request-id") or str(uuid.uuid4()),
        source_ip=req.client.host if req.client else "",
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    try:
        session = get_session()
        return HealthResponse(status="healthy", model_loaded=session is not None)
    except Exception as e:
        return HealthResponse(status="unhealthy", model_loaded=False)


def _predict_array(request: InferenceRequest) -> np.ndarray:
    """Run whichever serving path fits the history length. Shape (1, 12, 7)."""
    if len(request.readings) == FULL_HISTORY_STEPS:
        session = get_session()
        inputs = prepare_inputs_onnx(request)
        return session.run(None, inputs)[0]
    model = get_torch_model()
    inputs = prepare_inputs_torch(request)
    with torch.no_grad():
        return model(inputs).prediction.numpy()


def fhir_forecast(readings: list) -> dict:
    """Adapter for the FHIR facade: (time, mg/dL) pairs in, {horizon: (median,
    p10, p90)} out. Computes delta/rolling features server-side with the same
    definitions as spark/feature_job.py (sample stddev, windows of 3 and 12
    rows). Insulin/carb covariates aren't carried by FHIR Observations, so
    they're absent. The patient is encoded as unknown (index 0): an EHR
    patient is out-of-sample by definition, and we don't expose the training
    patient-id mapping."""
    s = pd.Series([v for _, v in readings], dtype=float)
    delta = s.diff()
    m15, sd15 = s.rolling(3, min_periods=1).mean(), s.rolling(3, min_periods=1).std()
    m60, sd60 = s.rolling(12, min_periods=1).mean(), s.rolling(12, min_periods=1).std()
    clean = lambda x: None if pd.isna(x) else float(x)  # noqa: E731
    req = InferenceRequest(
        patient_id="unknown",
        readings=[
            GlucoseReading(
                timestamp=t.isoformat().replace("+00:00", "Z"), glucose_value=v,
                delta=clean(delta.iloc[i]),
                rolling_mean_15=clean(m15.iloc[i]), rolling_std_15=clean(sd15.iloc[i]),
                rolling_mean_60=clean(m60.iloc[i]), rolling_std_60=clean(sd60.iloc[i]),
            )
            for i, (t, v) in enumerate(readings)
        ],
    )
    pred = _predict_array(req)
    return {
        h: (float(pred[0, idx, 3]), float(pred[0, idx, 1]), float(pred[0, idx, 5]))
        for h, idx in ((30, 5), (60, 11))
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: InferenceRequest, req: Request,
                  authorization: Optional[str] = Header(default=None)):
    # Fails closed only when this deployment actually has auth configured --
    # the standalone public demo image (no GLUCOPULSE_AUTH_MODE set) stays
    # open on purpose, same as _install_healthcare's docstring says. A real
    # clinical deployment sets auth, and /predict now honors it instead of
    # being a side door around the FHIR facade's guard().
    who = None
    if auth_enabled():
        try:
            who = authenticate(authorization)
        except HTTPException as exc:
            _audit_predict(exc.status_code, "denied", request.patient_id, req, None)
            raise

    try:
        last_time_ts = pd.Timestamp(request.readings[-1].timestamp)
        _check_not_stale(last_time_ts)

        prediction = _predict_array(request)  # Shape: (1, 12, 7) - 7 quantiles

        # Extract median (quantile 0.5 is at index 3 for 7 quantiles: 0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98)
        median_pred = prediction[0, :, 3]  # (12,)
        q10 = prediction[0, :, 1]  # 10th percentile
        q90 = prediction[0, :, 5]  # 90th percentile

        # T+30 = step 5 (0-indexed), T+60 = step 11
        t30_idx = 5
        t60_idx = 11
        _check_quantile_order(float(q10[t30_idx]), float(median_pred[t30_idx]), float(q90[t30_idx]), "T+30")
        _check_quantile_order(float(q10[t60_idx]), float(median_pred[t60_idx]), float(q90[t60_idx]), "T+60")

        last_time = np.datetime64(request.readings[-1].timestamp.replace('Z', '+00:00'))
        pred_time_30 = last_time + np.timedelta64(30, 'm')
        pred_time_60 = last_time + np.timedelta64(60, 'm')

        response = PredictionResponse(
            patient_id=request.patient_id,
            prediction_time=str(last_time),
            model_version=model_version(),
            disclaimer=PREDICT_DISCLAIMER,
            t30_min={
                "predicted_glucose": float(median_pred[t30_idx]),
                "prediction_interval_80pct": [float(q10[t30_idx]), float(q90[t30_idx])],
                "prediction_time": str(pred_time_30),
            },
            t60_min={
                "predicted_glucose": float(median_pred[t60_idx]),
                "prediction_interval_80pct": [float(q10[t60_idx]), float(q90[t60_idx])],
                "prediction_time": str(pred_time_60),
            },
        )
    except HTTPException as exc:
        _audit_predict(exc.status_code, "error", request.patient_id, req, who)
        raise

    _audit_predict(200, "success", request.patient_id, req, who)
    return response


class AlertReading(BaseModel):
    timestamp: str = Field(..., description="ISO timestamp, e.g. '2024-01-15T10:00:00Z'")
    glucose_value: float = Field(..., ge=40, le=400, description="CGM glucose in mg/dL (sensor limits 40-400)")


class AlertRequest(BaseModel):
    """Recent CGM readings, oldest first, 5 min apart (or 15 min, e.g. Libre history: heads-up tier only); send at
    least the last 20 min (30 min at 15-min spacing), ideally the last 2 h."""
    patient_id: str
    readings: list[AlertReading] = Field(..., min_length=4, max_length=288)


@app.post("/alerts")
async def alerts(request: AlertRequest, req: Request, authorization: Optional[str] = Header(default=None)):
    """Two-tier trend alert at the latest reading (serving/alerts.py; tested in docs/TRIAGE.md sections 9, 15-18).
    Stateless: the alert history is rebuilt from the readings sent, so send the same recent window each time."""
    from serving.alerts import evaluate
    who = None
    if auth_enabled():
        try:
            who = authenticate(authorization)
        except HTTPException as exc:
            _audit_predict(exc.status_code, "denied", request.patient_id, req, None, "alerts", "/alerts")
            raise
    try:
        times = [pd.Timestamp(r.timestamp) for r in request.readings]
        times = [t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC") for t in times]
        if any(b <= a for a, b in zip(times, times[1:])):
            raise HTTPException(422, detail="Readings must be in time order, oldest first, without duplicates.")
        _check_not_stale(times[-1])
        result = evaluate([(t.to_pydatetime(), r.glucose_value) for t, r in zip(times, request.readings)])
        if not result["enough"]:
            raise HTTPException(422, detail=("Cannot check: the latest readings are not a run of at least 4 readings "
                                             "5 minutes apart or 2 readings 15 minutes apart. This is not an "
                                             "all-clear."))
    except HTTPException as exc:
        _audit_predict(exc.status_code, "error", request.patient_id, req, who, "alerts", "/alerts")
        raise
    _audit_predict(200, "success", request.patient_id, req, who, "alerts", "/alerts")
    return {"patient_id": request.patient_id, "as_of": times[-1].isoformat(), **result}


def _install_healthcare() -> None:
    """Mount the FHIR facade. Fully optional: the public demo image doesn't
    ship the healthcare package's DB/auth config, and /predict stays open
    in that case -- but shares this same audit trail and model_version()
    once a deployment does configure auth (see predict())."""
    global _healthcare_audit
    from serving.healthcare import fhir_routes
    store = None
    if os.getenv("PG_HOST"):
        from serving.healthcare.pg_store import PostgresReadingStore
        store = PostgresReadingStore.from_env()
    _healthcare_audit = AuditLogger()
    synthetic = frozenset()
    registry = os.getenv("GLUCOPULSE_SYNTHETIC_REGISTRY")
    if registry:
        from serving.healthcare.synthetic import load_registry
        synthetic = frozenset(load_registry(registry))
    fhir_routes.install(app, audit=_healthcare_audit, forecast_fn=fhir_forecast, store=store,
                        model_version=model_version(), synthetic=synthetic)


_install_healthcare()


@app.get("/")
async def root():
    return {
        "service": "GlucoPulse Inference API",
        "version": "1.1.0",
        "model": "Temporal Fusion Transformer (ONNX for 24-step history, PyTorch checkpoint fallback for shorter)",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "alerts": "/alerts",
            "fhir": "/fhir/metadata",
            "docs": "/docs",
        },
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)