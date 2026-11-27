"""Web service for the per-person flow detector (FastAPI, 2026-11-15).

    uvicorn flowml.service:app --port 8000          then open http://127.0.0.1:8000/docs

Other programs send 10-s feature windows (the 32 features of detector.FEATURES, e.g. from
`flowml features`) and get the flow probability, label and monitoring flags back, computed with the
same functions as the command-line tool:

  GET  /health                         is the service running; which registry it uses
  GET  /detectors/{person}             registered versions with calibration information (= flowml info)
  POST /detectors/{person}/detect      windows -> p_flow, p_flow_smooth, label, monitoring flags
  POST /detectors/{person}/calibrate   labelled windows -> new registered detector (tag source = service)

Smoothing (p_flow_smooth, mean of the last 6 windows) uses the windows of one request only: send the
last six windows for a 60-s smoothed value. Detectors come from the MLflow registry in the folder
FLOWML_REGISTRY (default: the project folder, i.e. mlflow.db); once loaded they stay in memory.
Meant for local use (uvicorn listens on 127.0.0.1 by default); there is no login.
"""
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

import flowml
from flowml.config import PROJECT_ROOT

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")   # as in the CLI
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

MAX_WINDOWS = 10_000
PERSON_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_cache = {}                                       # (registry, person, version) -> Detector


def registry():
    return Path(os.environ.get("FLOWML_REGISTRY", PROJECT_ROOT))


class Windows(BaseModel):
    windows: list[dict[str, Any]] = Field(..., description="one object per 10-s window: the 32 features, "
                                          "optionally t_start_s, ecg_rejected_pct, eeg_max_abs_uv")


class CalibrationWindows(Windows):
    # called "register" in the request; another name inside Python ("register" is taken by pydantic)
    register_detector: bool = Field(True, alias="register", description="register the detector in the MLflow registry")


app = FastAPI(title="flowml detector service", version=flowml.__version__,
              description="Per-person flow vs frustration detector on 10-s windows of EEG, heart and "
                          "breathing features. Research prototype; see MODEL_CARD.md for limitations.")


# ---------------------------------------------------------------- helpers
def _person(person):
    if not PERSON_RE.fullmatch(person):          # fullmatch: '$' alone would let a final newline through
        raise HTTPException(422, "person id may only contain letters, digits, '-' and '_' (max 64)")
    return person


def _table(windows):
    from flowml.detector import FEATURES
    if not windows:
        raise HTTPException(422, "no windows sent")
    if len(windows) > MAX_WINDOWS:
        raise HTTPException(422, f"{len(windows)} windows; at most {MAX_WINDOWS} per request")
    w = pd.DataFrame(windows)
    missing = [c for c in FEATURES if c not in w.columns]
    if missing:
        raise HTTPException(422, f"missing {len(missing)} feature(s), e.g. {', '.join(missing[:5])}")
    try:
        w[FEATURES] = w[FEATURES].apply(pd.to_numeric, errors="raise").astype(float)
    except (ValueError, TypeError):
        raise HTTPException(422, "feature values must be numbers (or null for missing)") from None
    if np.isinf(w[FEATURES].to_numpy()).any():   # JSON 'Infinity' is accepted by the parser
        raise HTTPException(422, "feature values must be finite numbers (or null for missing)")
    return w


def _json(df):
    """DataFrame -> list of dicts with NaN as null (JSON has no NaN)."""
    return [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
            for r in df.astype(object).to_dict(orient="records")]


def _detector(person, version):
    from flowml.detector import load_detector, resolve_version
    root = registry()
    try:
        number = resolve_version(person, version, root)
    except LookupError as e:
        raise HTTPException(404, f"no detector for {person}: {e}") from None
    key = (str(root), person, number)
    if key not in _cache:
        _cache[key] = load_detector(person, version=number, root=root)
    return _cache[key]


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    return {"status": "ok", "version": flowml.__version__, "registry": str(registry())}


@app.get("/detectors/{person}")
def info(person: str):
    from flowml.detector import detector_versions, model_name
    versions = detector_versions(_person(person), registry())
    if not versions:
        raise HTTPException(404, f"no detector registered as {model_name(person)}")
    return {"person": person, "versions": versions}


@app.post("/detectors/{person}/detect")
def detect_windows(person: str, body: Windows,
                   version: str = Query("latest", description="'latest' or a version number")):
    from flowml.detector import detect
    from flowml.monitoring import flag_summary
    det = _detector(_person(person), version)
    w = _table(body.windows)
    if "t_start_s" in w.columns:
        w = w.sort_values("t_start_s", kind="stable", ignore_index=True)
    res = detect(det, w)
    keep = [c for c in ("t_start_s", "p_flow", "p_flow_smooth", "label", "flagged", "signal_flags",
                        "out_of_range", "n_out_of_range") if c in res.columns]
    return {"person": person, "version": det.version, "results": _json(res[keep]), "flags": flag_summary(res),
            "note": "p_flow_smooth uses only the windows of this request"}


@app.post("/detectors/{person}/calibrate")
def calibrate_windows(person: str, body: CalibrationWindows):
    from flowml.detector import CalibrationError, calibrate, model_name, save_detector
    from flowml.tracking import track_run
    w = _table(body.windows)
    if "state" not in w.columns:
        raise HTTPException(422, "calibration windows need a 'state' (flow or frustration)")
    try:
        det = calibrate(w, _person(person))
    except CalibrationError as e:
        raise HTTPException(422, f"calibration failed: {e}") from None
    version = None
    if body.register_detector:
        with track_run("flow-detector", det.person, {"source": "service"}, root=registry()) as run:
            version = int(save_detector(det, run, tags={"source": "service"}).registered_model_version)
    return {"person": person, "model": model_name(person), "registered_version": version,
            "n_windows": det.n_windows, "quality_check": det.quality, "warnings": det.warnings}
