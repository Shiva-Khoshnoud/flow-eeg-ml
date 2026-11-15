import numpy as np
import pandas as pd
import pytest

from flowml.detector import FEATURES, calibrate, detect
from flowml.monitoring import FLAG_COLUMNS, flag_summary, missing_quality_columns, monitor


def plausible(state, n=12, seed=0):
    """Windows with plausible signals: heart rate ~70 bpm, breathing ~15/min, clean ECG and EEG."""
    rng = np.random.default_rng(seed)
    w = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    w["hr_mean"] = 70 + rng.normal(size=n) + (3 if state == "flow" else 0)
    w["rsp_rate"] = 15 + rng.normal(size=n)
    w["state"], w["block"] = state, np.arange(n) // 6
    w["ecg_rejected_pct"], w["eeg_max_abs_uv"] = 0.0, 50.0
    return w


@pytest.fixture
def det():
    return calibrate(pd.concat([plausible("flow", seed=1), plausible("frustration", seed=2)],
                               ignore_index=True), "sub-96")


def test_plausible_windows_are_not_flagged(det):
    assert det.warnings == []                                  # no signal warning at calibration
    res = detect(det, plausible("flow", seed=3).drop(columns="state"))
    assert set(FLAG_COLUMNS) <= set(res.columns) and not res["flagged"].any()


def test_each_check_fires(det):
    w = plausible("flow", n=7, seed=4)
    w.loc[0, "hr_mean"] = 200                                  # heart rate out of range
    w.loc[1, "ecg_rejected_pct"] = 35                          # many rejected beats
    w.loc[2, "rsp_rate"] = 52                                  # breathing rate out of range
    w.loc[3, "eeg_max_abs_uv"] = 450                           # EEG artefact (> 400 µV)
    w.loc[4, "relpow_theta_central"] = np.nan                  # missing feature value
    w.loc[5, "faa"] = det.model.named_steps["standardscaler"].mean_[FEATURES.index("faa")] + 6 * \
        det.model.named_steps["standardscaler"].scale_[FEATURES.index("faa")]      # 6 SD away
    f = monitor(det.model, w, FEATURES)
    assert "heart rate 200 bpm" in f.loc[0, "signal_flags"]
    assert "35% of beats rejected" in f.loc[1, "signal_flags"]
    assert "breathing rate 52/min" in f.loc[2, "signal_flags"]
    assert "EEG 450 µV" in f.loc[3, "signal_flags"]
    assert "1 feature value(s) missing" in f.loc[4, "signal_flags"]
    assert f.loc[5, "out_of_range"] == "faa" and f.loc[5, "n_out_of_range"] == 1
    assert f.loc[:5, "flagged"].all() and not f.loc[6, "flagged"]
    assert flag_summary(f) == {"windows": 7, "flagged": 6, "out_of_calibration_range": 3, "signal_problems": 5}
    # heart rate 200 and breathing 52/min are also far outside this person's calibration range -> both checks


def test_flags_do_not_change_the_output(det):
    w = plausible("frustration", seed=5).drop(columns="state")
    w.loc[2, "rsp_rate"] = 60
    res = detect(det, w)
    p = det.model.predict_proba(w[FEATURES])[:, 1]
    assert np.allclose(res["p_flow"], p)
    assert np.allclose(res["p_flow_smooth"], pd.Series(p).rolling(6, min_periods=1).mean())


def test_older_tables_without_quality_columns(det):
    w = plausible("flow", seed=6).drop(columns=["ecg_rejected_pct", "eeg_max_abs_uv"])
    assert missing_quality_columns(w) == ["ecg_rejected_pct", "eeg_max_abs_uv"]
    assert not detect(det, w)["flagged"].any()                 # remaining checks still run


def test_calibration_warns_about_signal_problems():
    flow = plausible("flow", seed=7)
    flow.loc[:2, "rsp_rate"] = 55
    d = calibrate(pd.concat([flow, plausible("frustration", seed=8)], ignore_index=True), "sub-95")
    assert any("3 of 24 calibration windows have signal problems" in m for m in d.warnings)
