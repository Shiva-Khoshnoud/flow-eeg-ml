import numpy as np
import pandas as pd
import pytest

from flowml.detector import (FEATURES, MIN_WINDOWS_PER_STATE, CalibrationError, calibrate, detect,
                             extract_features, load_detector, save_detector)


def fake_windows(n_per_block=6, blocks=3, effect=2.0, seed=0):
    """Labelled windows where 'hr_mean' separates the states and everything else is noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for state in ("flow", "frustration"):
        for b in range(blocks):
            for w in range(n_per_block):
                r = dict(zip(FEATURES, rng.normal(size=len(FEATURES))))
                r["hr_mean"] += effect if state == "flow" else 0.0
                rows.append({"state": state, "block": b, "window": w, **r})
    return pd.DataFrame(rows)


def test_calibrate_and_detect_separate_the_states():
    det = calibrate(fake_windows(), "test")
    assert det.n_windows == {"flow": 18, "frustration": 18}
    assert det.quality["cv_folds"] == 9 and det.quality["cv_paired_acc"] > 0.8
    assert det.weights["hr_mean"] > 0                       # higher hr_mean -> flow
    new = fake_windows(seed=1)
    out_f, out_r = detect(det, new[new.state == "flow"]), detect(det, new[new.state == "frustration"])
    # C = 0.1 keeps probabilities near 0.5, so check the ranking and the smoothed labels
    assert out_f["p_flow"].mean() > out_r["p_flow"].mean() + 0.15
    assert (out_f["label"] == "flow").mean() > 0.8 and (out_r["label"] == "frustration").mean() > 0.8
    assert set(out_f.columns) >= {"p_flow", "p_flow_smooth", "label"} and "hr_mean" not in out_f.columns


def test_smoothing_is_mean_of_last_six_windows():
    det = calibrate(fake_windows(), "test")
    out = detect(det, fake_windows(seed=2).iloc[:10])
    assert out["p_flow_smooth"].iloc[0] == pytest.approx(out["p_flow"].iloc[0])
    assert out["p_flow_smooth"].iloc[9] == pytest.approx(out["p_flow"].iloc[4:10].mean())


def test_calibration_checks():
    w = fake_windows()
    with pytest.raises(CalibrationError, match="at least"):
        calibrate(w[(w.state == "frustration") | (w.window < 1)], "test")      # only 3 flow windows
    with pytest.raises(CalibrationError, match="missing columns"):
        calibrate(w.drop(columns="rmssd"), "test")
    with pytest.raises(CalibrationError, match="without any value"):
        calibrate(w.assign(rmssd=np.nan), "test")
    assert MIN_WINDOWS_PER_STATE == 12
    two_min = w[w.block < 2]                                                # exactly 12 per state
    assert calibrate(two_min, "test").quality["cv_folds"] == 4


def test_missing_values_are_filled_with_calibration_means():
    w = fake_windows()
    w.loc[w.index[:5], "rmssd"] = np.nan
    det = calibrate(w, "test")
    out = detect(det, fake_windows(seed=3).assign(rmssd=np.nan).iloc[:6])
    assert out["p_flow"].notna().all()


def test_save_and_load_through_mlflow_registry(tmp_path):
    from flowml.tracking import track_run
    det = calibrate(fake_windows(), "sub-99")
    for _ in range(2):                                                      # two versions
        with track_run("flow-detector", "sub-99", root=tmp_path) as run:
            save_detector(det, run, {"heldout_paired_acc": 1.0}, tags={"purpose": "test"})
    new = fake_windows(seed=4)
    loaded = load_detector("sub-99", root=tmp_path)
    assert np.allclose(detect(loaded, new)["p_flow"], detect(det, new)["p_flow"])
    assert loaded.n_windows == det.n_windows and loaded.quality["cv_folds"] == det.quality["cv_folds"]
    assert load_detector("sub-99", version=1, root=tmp_path) is not None
    from mlflow import MlflowClient
    from flowml.tracking import tracking_uri
    versions = MlflowClient(tracking_uri(tmp_path)).search_model_versions("name='flow-detector-sub-99'")
    assert len(versions) == 2 and all(v.tags.get("purpose") == "test" for v in versions)
    import mlflow
    pyfunc = mlflow.pyfunc.load_model("models:/flow-detector-sub-99/latest")  # generic interface: probabilities
    assert np.allclose(np.asarray(pyfunc.predict(new[FEATURES]))[:, 1], detect(det, new)["p_flow"])


def test_registry_still_loads_after_moving_the_folder(tmp_path):
    """MLflow stores absolute paths; a moved registry (or one mounted into Docker) must still load."""
    import shutil
    from flowml.tracking import track_run
    det = calibrate(fake_windows(), "sub-96")
    old = tmp_path / "old"
    with track_run("flow-detector", "sub-96", root=old) as run:
        save_detector(det, run)
    new_root = tmp_path / "moved" / "registry"
    shutil.copytree(old, new_root)
    shutil.rmtree(old / "mlruns")                       # the model files are no longer where MLflow says
    loaded = load_detector("sub-96", root=new_root)
    windows = fake_windows(seed=5)
    assert np.allclose(detect(loaded, windows)["p_flow"], detect(det, windows)["p_flow"])
    assert loaded.version == 1 and loaded.n_windows == det.n_windows


def test_extract_features_from_signals():
    import neurokit2 as nk
    from flowml.spectral import REGIONS
    chans = [c for chs in REGIONS.values() for c in chs]
    sf_e, sf_p, dur = 250, 250, 40
    rng = np.random.default_rng(0)
    eeg = rng.normal(0, 1e-5, (len(chans), sf_e * dur))
    ecg = nk.ecg_simulate(duration=dur, sampling_rate=sf_p, heart_rate=70, random_state=0)
    rsp = nk.rsp_simulate(duration=dur, sampling_rate=sf_p, respiratory_rate=15, random_state=0)
    f = extract_features(eeg, chans, sf_e, ecg, rsp, sf_p)
    assert list(f["t_start_s"]) == [0, 10, 20, 30]
    assert set(FEATURES) <= set(f.columns)
    assert f["hr_mean"].between(60, 80).all()
