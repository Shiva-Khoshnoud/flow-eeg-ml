"""Per-person flow detector: calibrate once on labelled data, then detect every 10 s (2026-11-02).

The detector is the main within-person model (scripts/within_person_10s.py) used in two phases:
  calibrate  (training)   fit missing-value filling, standardisation and logistic regression (C = 0.1)
                          on one person's labelled 10-s windows (flow / frustration)
  detect     (inference)  apply the fitted model to new, unlabelled 10-s windows of the same person:
                          flow probability per window, a 60-s smoothed probability and a label
                          (flow if the smoothed probability is above 0.5)

Inputs are the 32 window features of the main analysis (6 heart + breathing, 26 EEG without
temporal sites). extract_features() computes them from a person's cleaned EEG, ECG and breathing
signals. Detectors are saved and versioned in the MLflow model registry as flow-detector-<person>.
"""
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from flowml.monitoring import monitor, signal_flags
from flowml.spectral import REGIONS, feature_names, window_features
from flowml.within_person import CONTEXT_S, WIN_PHYSIO, WIN_S, physio_window_rows

FEATURES = WIN_PHYSIO + [c for c in feature_names() if not c.endswith("_temporal")]
# EEG channels behind the features (temporal sites excluded); used for the amplitude check
FEATURE_CHANNELS = [c for r, chs in REGIONS.items() if r != "temporal" for c in chs]
STATES = ("flow", "frustration")
MIN_WINDOWS_PER_STATE = 12      # 2 minutes of 10-s windows per state
SMOOTH_WINDOWS = 6              # smoothed probability = mean of the last 6 windows (60 s)
MAX_MISSING_SHARE = 0.2         # warn if more than 20% of the calibration values are missing
# MLflow stores scikit-learn models in the safe skops format, which only loads listed types
SKOPS_TRUSTED = ["numpy.dtype"]


class CalibrationError(ValueError):
    """The calibration data cannot give a usable detector."""


# ---------------------------------------------------------------- features
def extract_features(eeg, ch_names, eeg_sfreq, ecg, rsp, phys_sfreq, win_s=WIN_S, context_s=CONTEXT_S,
                     blocks=None):
    """One continuous recording -> one row per 10-s window (t_start_s + the 32 features).
    eeg: channels x samples (cleaned, average reference, volts); ecg, rsp: 1-D arrays covering the
    same time span. Breathing-rate variability uses the 30 s around each window, inside the recording.
    blocks: optional list of (start, end) seconds, e.g. the study's [(0, 60), (90, 150), (180, 240)];
    then only windows inside the blocks are returned (with a 'block' column, 0, 1, ...) and the 30-s
    context stays inside each window's block, as in the study."""
    duration = min(eeg.shape[1] / eeg_sfreq, len(ecg) / phys_sfreq, len(rsp) / phys_sfreq)
    if blocks is None:
        spans = [(float(s), 0.0, duration) for s in np.arange(0, int(duration // win_s)) * win_s]
        ids = [None] * len(spans)
    else:
        if max(b for _, b in blocks) > duration + 1e-9:
            raise ValueError(f"blocks end at {max(b for _, b in blocks):g} s, the signals at {duration:.1f} s")
        spans, ids = [], []
        for k, (a, b) in enumerate(blocks):
            for w in range(int((b - a) // win_s)):
                spans.append((a + w * win_s, a, b)); ids.append(k)
    if len(spans) == 0:
        raise ValueError(f"recording shorter than one {win_s}-s window")
    physio = physio_window_rows(ecg, rsp, phys_sfreq, spans, win_s, context_s)
    amp_idx = [i for i, c in enumerate(ch_names) if c in FEATURE_CHANNELS]
    rows = []
    for (s, _, _), k, p in zip(spans, ids, physio):
        i0 = int(round(s * eeg_sfreq))
        x = eeg[:, i0:i0 + int(win_s * eeg_sfreq)]
        eegf = window_features(x, ch_names, eeg_sfreq)
        rows.append({"t_start_s": float(s), **({} if k is None else {"block": k}),
                     **p, **{k_: eegf[k_] for k_ in FEATURES if k_ in eegf},
                     "eeg_max_abs_uv": float(np.abs(x[amp_idx]).max() * 1e6)})   # monitoring, not a feature
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- calibration
def _check(windows):
    missing_cols = [c for c in FEATURES + ["state"] if c not in windows.columns]
    if missing_cols:
        raise CalibrationError(f"missing columns: {', '.join(missing_cols)}")
    bad = set(windows["state"]) - set(STATES)
    if bad:
        raise CalibrationError(f"unknown states {sorted(bad)}; use {STATES}")
    counts = windows["state"].value_counts()
    for st in STATES:
        if counts.get(st, 0) < MIN_WINDOWS_PER_STATE:
            raise CalibrationError(f"{counts.get(st, 0)} {st} windows; at least {MIN_WINDOWS_PER_STATE} "
                                   f"({MIN_WINDOWS_PER_STATE * WIN_S // 60} min) per state are needed")
    warnings = []
    share = float(windows[FEATURES].isna().to_numpy().mean())
    if share > MAX_MISSING_SHARE:
        warnings.append(f"{share:.0%} of feature values are missing")
    all_missing = [c for c in FEATURES if windows[c].isna().all()]
    if all_missing:
        raise CalibrationError(f"features without any value: {', '.join(all_missing)}")
    return {st: int(counts[st]) for st in STATES}, warnings


MODEL_DESCRIPTION = "SimpleImputer(mean) + StandardScaler + LogisticRegression(C=0.1)"


def _new_model():
    return make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(),
                         LogisticRegression(C=0.1, max_iter=1000))


def _quality(windows):
    """Leave-one-block-per-state-out check on the calibration data (needs a 'block' column and at
    least 2 blocks per state). Returns expected paired accuracy and window AUC, or None."""
    from sklearn.metrics import roc_auc_score
    if "block" not in windows.columns:
        return None
    fb = sorted(windows.loc[windows.state == "flow", "block"].unique())
    rb = sorted(windows.loc[windows.state == "frustration", "block"].unique())
    if len(fb) < 2 or len(rb) < 2:
        return None
    paired, auc = [], []
    for i in fb:
        for j in rb:
            test = ((windows.state == "flow") & (windows.block == i)) | ((windows.state == "frustration") & (windows.block == j))
            m = _new_model().fit(windows.loc[~test, FEATURES], windows.loc[~test, "state"] == "flow")
            p = m.predict_proba(windows.loc[test, FEATURES])[:, 1]
            is_flow = (windows.loc[test, "state"] == "flow").to_numpy()
            pa, pb = p[is_flow].mean(), p[~is_flow].mean()
            paired.append(1.0 if pa > pb else 0.5 if pa == pb else 0.0)
            auc.append(roc_auc_score(is_flow, p))
    return {"cv_paired_acc": float(np.mean(paired)), "cv_window_auc": float(np.mean(auc)),
            "cv_folds": len(paired)}


def calibrate(windows, person):
    """Fit one person's detector on labelled windows (columns: the 32 FEATURES and state = 'flow' or
    'frustration'; optional 'block' for the quality check). Returns a Detector."""
    counts, warnings = _check(windows)
    n_sig = int((signal_flags(windows, FEATURES) != "").sum())
    if n_sig:
        warnings.append(f"{n_sig} of {len(windows)} calibration windows have signal problems "
                        "(implausible heart rate, rejected beats, breathing rate or EEG amplitude)")
    model = _new_model().fit(windows[FEATURES], windows["state"] == "flow")
    return Detector(model=model, person=str(person), n_windows=counts, quality=_quality(windows),
                    warnings=warnings)


class Detector:
    """A calibrated per-person detector: the fitted pipeline plus calibration information."""

    def __init__(self, model, person, n_windows=None, quality=None, warnings=None):
        self.model, self.person = model, person
        self.n_windows, self.quality, self.warnings = n_windows or {}, quality, warnings or []

    @property
    def weights(self):
        """Logistic-regression weight per feature (on standardised features; + = toward flow)."""
        return pd.Series(self.model[-1].coef_[0], index=FEATURES)

    def detect(self, windows):
        return detect(self, windows)


# ---------------------------------------------------------------- detection
def detect(detector, windows, smooth=SMOOTH_WINDOWS):
    """New windows of one continuous recording, in time order -> per window:
    p_flow (this 10-s window), p_flow_smooth (mean of the last `smooth` windows, fewer at the start)
    and label ('flow' if p_flow_smooth > 0.5, else 'frustration'), plus the monitoring flags
    (flowml.monitoring: n_out_of_range, out_of_range, signal_flags, flagged), which change nothing else."""
    missing = [c for c in FEATURES if c not in windows.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    model = detector.model if isinstance(detector, Detector) else detector
    out = windows.drop(columns=[c for c in FEATURES], errors="ignore").copy()
    out["p_flow"] = model.predict_proba(windows[FEATURES])[:, 1]
    out["p_flow_smooth"] = out["p_flow"].rolling(smooth, min_periods=1).mean()
    out["label"] = np.where(out["p_flow_smooth"] > 0.5, "flow", "frustration")
    return pd.concat([out, monitor(model, windows, FEATURES)], axis=1)


# ---------------------------------------------------------------- MLflow model registry
def model_name(person):
    return f"flow-detector-{person}"


def save_detector(detector, run, extra_metrics=None, tags=None):
    """Register the detector in the MLflow model registry (new version under flow-detector-<person>)
    inside an active tracking run (flowml.tracking.track_run); logs calibration info with it.
    `tags` (e.g. {"purpose": "demo"}) are set on the run and on the new model version.
    Loaded with mlflow.pyfunc, the model returns predict_proba: columns p(frustration), p(flow)."""
    import mlflow
    from mlflow import MlflowClient
    from mlflow.models import infer_signature
    run.log_params({"person": detector.person, "features": len(FEATURES), "min_windows_per_state": MIN_WINDOWS_PER_STATE,
                    "model": MODEL_DESCRIPTION, **{f"n_windows_{k}": v for k, v in detector.n_windows.items()}})
    run.log_metrics({**(detector.quality or {}), **(extra_metrics or {})})
    if detector.warnings:
        mlflow.set_tag("calibration_warnings", "; ".join(detector.warnings))
    if tags:
        mlflow.set_tags(tags)
    example = pd.DataFrame([dict.fromkeys(FEATURES, 0.0)])
    info = mlflow.sklearn.log_model(detector.model, name="detector", registered_model_name=model_name(detector.person),
                                    signature=infer_signature(example, detector.model.predict_proba(example)),
                                    input_example=example, pyfunc_predict_fn="predict_proba",
                                    skops_trusted_types=SKOPS_TRUSTED)
    if tags and info.registered_model_version is not None:
        client = MlflowClient()
        for k, v in tags.items():
            client.set_model_version_tag(model_name(detector.person), str(info.registered_model_version), k, str(v))
    return info


def load_detector(person, version="latest", root=None):
    """Load a registered detector ('latest' or a version number) as a Detector, with the window
    counts, quality check and warnings logged in the run that registered it."""
    import mlflow
    from mlflow import MlflowClient
    from flowml.config import PROJECT_ROOT
    from flowml.tracking import tracking_uri
    uri = tracking_uri(root or PROJECT_ROOT)
    mlflow.set_tracking_uri(uri)
    client, name = MlflowClient(uri), model_name(person)
    if version == "latest":
        versions = client.search_model_versions(f"name='{name}'")
        if not versions:
            raise LookupError(f"no registered detector '{name}'")
        mv = max(versions, key=lambda v: int(v.version))
    else:
        mv = client.get_model_version(name, str(version))
    model = mlflow.sklearn.load_model(_model_files(client, mv, root or PROJECT_ROOT))
    data = client.get_run(mv.run_id).data
    quality = {k: (int(v) if k == "cv_folds" else v) for k, v in data.metrics.items() if k.startswith("cv_")}
    n_windows = {k.removeprefix("n_windows_"): int(v) for k, v in data.params.items() if k.startswith("n_windows_")}
    warnings = data.tags["calibration_warnings"].split("; ") if "calibration_warnings" in data.tags else []
    det = Detector(model=model, person=str(person), n_windows=n_windows, quality=quality or None,
                   warnings=warnings)
    det.version = int(mv.version)
    return det


def _model_files(client, mv, root):
    """Where a registered version's model files are. MLflow stores the absolute path of the folder at
    registration time (e.g. D:/.../mlruns/...); if that path does not exist here (registry moved, or
    mounted into a Docker container as /registry), the same files are looked up under <root>/mlruns."""
    from pathlib import Path
    from urllib.parse import unquote, urlparse
    from urllib.request import url2pathname
    from flowml.tracking import ARTIFACT_DIR
    location = client.get_logged_model(mv.source.removeprefix("models:/")).artifact_location
    parsed = urlparse(location)
    if parsed.scheme != "file" or Path(url2pathname(parsed.path)).exists():
        return location                                  # found where it was registered (or not a folder)
    parts = unquote(parsed.path).split("/")
    if ARTIFACT_DIR not in parts:
        return location
    last = len(parts) - 1 - parts[::-1].index(ARTIFACT_DIR)          # the last 'mlruns' in the path
    moved = Path(root, *parts[last:])
    return moved.resolve().as_uri() if moved.exists() else location


def resolve_version(person, version="latest", root=None):
    """The registered version number that `version` ('latest' or a number) refers to; LookupError if none."""
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException
    from flowml.config import PROJECT_ROOT
    from flowml.tracking import tracking_uri
    client, name = MlflowClient(tracking_uri(root or PROJECT_ROOT)), model_name(person)
    if version == "latest":
        versions = client.search_model_versions(f"name='{name}'")
        if not versions:
            raise LookupError(f"no registered detector '{name}'")
        return max(int(v.version) for v in versions)
    try:
        return int(client.get_model_version(name, str(version)).version)
    except MlflowException:
        raise LookupError(f"no version {version} of '{name}'") from None


def detector_versions(person, root=None):
    """All registered versions of a person's detector with their calibration information (used by
    `flowml info` and the web service). Empty list if none is registered."""
    from mlflow import MlflowClient
    from flowml.config import PROJECT_ROOT
    from flowml.tracking import tracking_uri
    client = MlflowClient(tracking_uri(root or PROJECT_ROOT))
    out = []
    for v in sorted(client.search_model_versions(f"name='{model_name(person)}'"), key=lambda v: int(v.version)):
        run = client.get_run(v.run_id).data
        m, p = run.metrics, run.params
        out.append({
            "version": int(v.version),
            "created": pd.Timestamp(v.creation_timestamp, unit="ms").strftime("%Y-%m-%d %H:%M"),
            "tags": dict(sorted(v.tags.items())),
            "n_windows": {k.removeprefix("n_windows_"): int(val) for k, val in p.items() if k.startswith("n_windows_")},
            "quality": ({"cv_paired_acc": m["cv_paired_acc"], "cv_window_auc": m["cv_window_auc"]}
                        if "cv_paired_acc" in m else None),
            "warnings": run.tags["calibration_warnings"].split("; ") if "calibration_warnings" in run.tags else [],
        })
    return out
