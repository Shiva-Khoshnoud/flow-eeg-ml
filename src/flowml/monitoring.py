"""Input monitoring for the per-person detector: flags, never corrections (2026-11-06).

Two kinds of checks per 10-s window:
  signal plausibility  heart rate outside 40-180 bpm or missing; more than 20% of the window's beat
                       intervals rejected by physio.clean_rr; breathing rate outside 4-40 per minute or
                       missing; cleaned EEG above 400 µV on the feature channels (temporal sites
                       excluded); missing feature values
  calibration range    a feature more than 5 SD away from that person's calibration windows. The mean
                       and SD come from the detector's own StandardScaler, so detectors registered
                       before monitoring existed are checked as well.
The thresholds are conventions chosen to catch rare extremes (rates on the study data in the README),
not validated cut-offs. Flags do not change p_flow, p_flow_smooth or labels.
"""
import numpy as np
import pandas as pd

MAX_Z = 5.0                       # calibration range: |z| above this
HR_RANGE = (40.0, 180.0)          # bpm
MAX_ECG_REJECTED_PCT = 20.0       # % of beat intervals in the window rejected by clean_rr
RSP_RANGE = (4.0, 40.0)           # breaths per minute
MAX_EEG_UV = 400.0                # µV, max |EEG| on the feature channels (user's choice: clear artefacts only)
QUALITY_COLUMNS = ["ecg_rejected_pct", "eeg_max_abs_uv"]   # written by detector.extract_features
FLAG_COLUMNS = ["n_out_of_range", "out_of_range", "signal_flags", "flagged"]


def signal_flags(windows, features):
    """One text per window listing implausible signals ('' if none)."""
    flags = []
    for _, r in windows.iterrows():
        f = []
        hr = r.get("hr_mean", np.nan)
        if pd.isna(hr):
            f.append("no heart rate")
        elif not HR_RANGE[0] <= hr <= HR_RANGE[1]:
            f.append(f"heart rate {hr:.0f} bpm")
        rej = r.get("ecg_rejected_pct", np.nan)
        if pd.notna(rej) and rej > MAX_ECG_REJECTED_PCT:
            f.append(f"{rej:.0f}% of beats rejected")
        rsp = r.get("rsp_rate", np.nan)
        if pd.isna(rsp):
            f.append("no breathing rate")
        elif not RSP_RANGE[0] <= rsp <= RSP_RANGE[1]:
            f.append(f"breathing rate {rsp:.0f}/min")
        uv = r.get("eeg_max_abs_uv", np.nan)
        if pd.notna(uv) and uv > MAX_EEG_UV:
            f.append(f"EEG {uv:.0f} µV")
        n_missing = int(sum(pd.isna(r.get(c, np.nan)) for c in features))
        if n_missing:
            f.append(f"{n_missing} feature value(s) missing")
        flags.append("; ".join(f))
    return pd.Series(flags, index=windows.index, dtype=object)


def range_flags(model, windows, features):
    """Features more than MAX_Z SD from the calibration mean, per window: (count, names)."""
    scaler = model.named_steps["standardscaler"]
    z = (windows[features].to_numpy(float) - scaler.mean_) / scaler.scale_
    out = np.abs(z) > MAX_Z                       # missing values give NaN -> not out of range
    names = [", ".join(f for f, o in zip(features, row) if o) for row in out]
    return pd.Series(out.sum(axis=1), index=windows.index), pd.Series(names, index=windows.index, dtype=object)


def monitor(model, windows, features):
    """All flag columns for the windows (FLAG_COLUMNS)."""
    n, names = range_flags(model, windows, features)
    sig = signal_flags(windows, features)
    return pd.DataFrame({"n_out_of_range": n, "out_of_range": names, "signal_flags": sig,
                         "flagged": (n > 0) | (sig != "")}, index=windows.index)


def missing_quality_columns(windows):
    """Signal-quality columns absent from a table (e.g. older feature tables): their checks are skipped."""
    return [c for c in QUALITY_COLUMNS if c not in windows.columns]


def flag_summary(result):
    """Counts for printing / summary.json from a table with FLAG_COLUMNS."""
    return {"windows": int(len(result)), "flagged": int(result["flagged"].sum()),
            "out_of_calibration_range": int((result["n_out_of_range"] > 0).sum()),
            "signal_problems": int((result["signal_flags"] != "").sum())}
