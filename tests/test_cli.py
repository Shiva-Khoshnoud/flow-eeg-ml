import numpy as np
import pandas as pd
import pytest

from flowml.cli import main
from flowml.detector import FEATURES

# the 31 recorded EEG channels of the study (Fz, the online reference, is not recorded)
EEG_RECORDED = ["Fp1", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7", "TP9", "CP5", "CP1", "Pz", "P3", "P7", "O1",
                "Oz", "O2", "P4", "P8", "TP10", "CP6", "CP2", "Cz", "C4", "T8", "FT10", "FC6", "FC2", "F4", "F8", "Fp2"]


def windows(state, effect=2.0, blocks=2, n_per_block=6, seed=0, t0=0.0):
    """Synthetic window table of one recording span: 'hr_mean' separates the states."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(blocks * n_per_block):
        r = dict(zip(FEATURES, rng.normal(size=len(FEATURES))))
        r["hr_mean"] += effect if state == "flow" else 0.0
        rows.append({"t_start_s": t0 + 10.0 * k, "state": state, "block": k // n_per_block, **r})
    return pd.DataFrame(rows)


@pytest.fixture
def tables(tmp_path):
    paths = {}
    for st, seed in (("flow", 1), ("frustration", 2)):
        paths[st] = tmp_path / f"{st}.csv"
        windows(st, seed=seed).to_csv(paths[st], index=False)
    return paths


def test_calibrate_detect_info_round_trip(tmp_path, tables, capsys):
    root = str(tmp_path)
    assert main(["calibrate", "--person", "sub-99", "--windows", str(tables["flow"]), str(tables["frustration"]),
                 "--root", root]) == 0
    out = capsys.readouterr().out
    assert "12 flow and 12 frustration windows" in out and "4 folds" in out and "version 1" in out

    later = pd.concat([windows("flow", seed=3, t0=600), windows("frustration", seed=4, t0=0)])
    later = later.drop(columns="state").sample(frac=1, random_state=0)       # shuffled rows, no labels
    later.to_parquet(tmp_path / "later.parquet")
    res_path = tmp_path / "res" / "detected.csv"
    assert main(["detect", "--person", "sub-99", "--windows", str(tmp_path / "later.parquet"),
                 "--out", str(res_path), "--root", root]) == 0
    res = pd.read_csv(res_path)
    assert len(res) == 24 and {"p_flow", "p_flow_smooth", "label"} <= set(res.columns)
    assert res["t_start_s"].is_monotonic_increasing                         # sorted before smoothing
    assert (res[res.t_start_s >= 600]["label"] == "flow").mean() > 0.8
    assert (res[res.t_start_s < 600]["label"] == "frustration").mean() > 0.8

    capsys.readouterr()
    assert main(["info", "--person", "sub-99", "--root", root]) == 0
    out = capsys.readouterr().out
    assert "1 version(s)" in out and "source=cli" in out and "flow 12 / frustration 12" in out


def test_no_register_and_input_errors(tmp_path, tables, capsys):
    root = str(tmp_path)
    assert main(["calibrate", "--person", "sub-98", "--windows", str(tables["flow"]), str(tables["frustration"]),
                 "--no-register", "--root", root]) == 0
    assert "not registered" in capsys.readouterr().out
    assert main(["info", "--person", "sub-98", "--root", root]) == 2                 # nothing registered
    assert "no detector registered" in capsys.readouterr().err

    short = tmp_path / "short.csv"
    windows("flow", blocks=1).to_csv(short, index=False)                           # only 6 flow windows
    assert main(["calibrate", "--person", "sub-98", "--windows", str(short), str(tables["frustration"]),
                 "--root", root]) == 2
    assert "calibration failed" in capsys.readouterr().err
    assert main(["detect", "--person", "sub-98", "--windows", str(tables["flow"]), "--out",
                 str(tmp_path / "x.csv"), "--root", root]) == 2
    assert "no detector for sub-98" in capsys.readouterr().err
    assert main(["calibrate", "--person", "x", "--windows", str(tmp_path / "missing.csv"), "--root", root]) == 2


def fake_recording(path, minutes=2.0, sfreq=250, independent=False, seed=0):
    """Raw recording as in the study: 31 EEG channels (Fz is the unrecorded reference), ECG and RP.
    EEG mixes 4 shared sources plus noise (channels correlate like real EEG); independent=True gives
    pure noise, so every channel looks bad."""
    import mne
    import neurokit2 as nk
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 * sfreq)
    if independent:
        eeg = rng.normal(size=(len(EEG_RECORDED), n)) * 10
    else:
        src = mne.filter.filter_data(np.cumsum(rng.normal(size=(4, n)), axis=1), sfreq, 1, 40, verbose="error")
        src /= src.std(axis=1, keepdims=True)
        eeg = rng.uniform(-1, 1, size=(len(EEG_RECORDED), 4)) @ src * 10 + rng.normal(size=(len(EEG_RECORDED), n))
    ecg = nk.ecg_simulate(duration=int(minutes * 60), sampling_rate=sfreq, heart_rate=70, random_state=seed)[:n]
    rsp = nk.rsp_simulate(duration=int(minutes * 60), sampling_rate=sfreq, respiratory_rate=15, random_state=seed)[:n]
    info = mne.create_info(EEG_RECORDED + ["ECG", "RP"], sfreq, ["eeg"] * len(EEG_RECORDED) + ["misc", "misc"])
    mne.io.RawArray(np.vstack([eeg * 1e-6, ecg * 1e-3, rsp]), info, verbose="error").save(path, verbose="error")
    return path


def test_preprocess_cleans_a_recording(tmp_path, capsys):
    import mne
    raw = fake_recording(tmp_path / "rec_raw.fif")
    out = tmp_path / "clean" / "sub-99_clean_raw.fif"
    assert main(["preprocess", "--raw", str(raw), "--out", str(out), "--qc", str(tmp_path / "qc.csv")]) == 0
    clean = mne.io.read_raw_fif(out, verbose="error")
    assert "Fz" in clean.ch_names and "ECG" in clean.ch_names and "RP" not in clean.ch_names
    assert clean.info["sfreq"] == 250 and clean.info["custom_ref_applied"]
    qc = pd.read_csv(tmp_path / "qc.csv")
    assert qc.loc[0, "minutes"] == pytest.approx(2.0, abs=0.01) and "n_ica_removed" in qc.columns
    assert "ICA components removed" in capsys.readouterr().out


def test_preprocess_input_errors(tmp_path, capsys):
    noise = fake_recording(tmp_path / "noise_raw.fif", minutes=1.0, independent=True)
    assert main(["preprocess", "--raw", str(noise), "--out", str(tmp_path / "x_raw.fif")]) == 2
    assert "bad channels" in capsys.readouterr().err                         # every channel looks bad
    assert main(["preprocess", "--raw", str(noise), "--out", str(tmp_path / "x.fif")]) == 2
    assert "_raw.fif" in capsys.readouterr().err
    assert main(["preprocess", "--raw", str(noise), "--out", str(tmp_path / "x_raw.fif"),
                 "--crop-minutes", "25"]) == 2                               # recording too short
    assert "need 25" in capsys.readouterr().err


def test_run_whole_workflow(tmp_path, capsys):
    """Raw recording + periods -> cleaned EEG, windows of the study's blocks, held-out detection, registry."""
    import json
    raw = fake_recording(tmp_path / "rec_raw.fif", minutes=9.0, seed=1)
    root, out = str(tmp_path), tmp_path / "res"
    assert main(["run", "--raw", str(raw), "--person", "sub-97", "--flow", "20", "280",
                 "--frustration", "290", "530", "--out-dir", str(out), "--root", root]) == 0
    assert "the first 240 s (20-260 s) are used" in capsys.readouterr().out
    w = pd.read_csv(out / "windows.csv")
    assert len(w) == 36 and set(FEATURES) <= set(w.columns)
    flow = w[w.state == "flow"]
    assert list(flow.t_start_s[flow.block == 1]) == [110, 120, 130, 140, 150, 160]     # 90-150 s after 20 s
    assert (w.role == "test").sum() == 12 and set(w.block[w.role == "test"]) == {2}
    det = pd.read_csv(out / "detection.csv")
    assert len(det) == 12 and set(det.role) == {"test"} and {"p_flow", "p_flow_smooth", "label"} <= set(det.columns)
    assert {"flagged", "signal_flags", "out_of_range", "n_out_of_range"} <= set(det.columns)
    assert {"ecg_rejected_pct", "eeg_max_abs_uv"} <= set(w.columns)
    s = json.loads((out / "summary.json").read_text())
    assert s["heldout_flags"]["windows"] == 12
    assert s["n_windows"] == {"flow": 12, "frustration": 12} and s["registered_version"] == 1
    assert {"paired_acc", "window_auc", "label_acc_smooth"} <= set(s["heldout"])
    assert (out / "sub-97_clean_raw.fif").exists()

    # input errors are found before the slow cleaning step
    args = ["run", "--raw", str(raw), "--person", "x", "--out-dir", str(out), "--root", root]
    assert main(args + ["--flow", "20", "200", "--frustration", "290", "530"]) == 2
    assert "at least 240 s" in capsys.readouterr().err
    assert main(args + ["--flow", "20", "280", "--frustration", "200", "450"]) == 2
    assert "overlap" in capsys.readouterr().err
    assert main(args + ["--flow", "20", "280", "--frustration", "300", "600"]) == 2
    assert "outside the recording" in capsys.readouterr().err


def test_features_from_recordings(tmp_path, capsys):
    import mne
    import neurokit2 as nk
    from flowml.spectral import REGIONS
    chans = [c for chs in REGIONS.values() for c in chs]
    dur, sf_e, sf_p = 60, 250, 250
    rng = np.random.default_rng(0)
    eeg = mne.io.RawArray(rng.normal(0, 1e-5, (len(chans), sf_e * dur)),
                          mne.create_info(chans, sf_e, "eeg"), verbose="error")
    eeg.save(tmp_path / "clean_raw.fif", verbose="error")
    ecg = nk.ecg_simulate(duration=dur, sampling_rate=sf_p, heart_rate=70, random_state=0)
    rsp = nk.rsp_simulate(duration=dur, sampling_rate=sf_p, respiratory_rate=15, random_state=0)
    phys = mne.io.RawArray(np.vstack([ecg, rsp]), mne.create_info(["ECG", "RP"], sf_p, ["ecg", "misc"]),
                           verbose="error")
    phys.save(tmp_path / "physio_raw.fif", verbose="error")

    out = tmp_path / "flow.csv"
    assert main(["features", "--eeg", str(tmp_path / "clean_raw.fif"), "--physio", str(tmp_path / "physio_raw.fif"),
                 "--start-s", "10", "--end-s", "45", "--state", "flow", "--out", str(out)]) == 0
    f = pd.read_csv(out)
    assert list(f["t_start_s"]) == [10, 20, 30]                                  # 35 s -> 3 full windows
    assert set(FEATURES) <= set(f.columns) and (f["state"] == "flow").all() and list(f["block"]) == [0, 0, 0]
    assert f["hr_mean"].between(60, 80).all()

    assert main(["features", "--eeg", str(tmp_path / "clean_raw.fif"), "--physio", str(tmp_path / "physio_raw.fif"),
                 "--end-s", "100", "--out", str(out)]) == 2                      # beyond the recording
    assert "outside the EEG recording" in capsys.readouterr().err
    assert main(["features", "--eeg", str(tmp_path / "clean_raw.fif"), "--physio", str(tmp_path / "physio_raw.fif"),
                 "--rsp-channel", "RESP", "--out", str(out)]) == 2
    assert "not in" in capsys.readouterr().err


def test_to_json_selects_windows_and_matches_flowml_detect(tmp_path, tables, capsys, monkeypatch):
    import json
    from fastapi.testclient import TestClient
    import flowml.service as service
    root = str(tmp_path)
    assert main(["calibrate", "--person", "sub-97", "--windows", str(tables["flow"]), str(tables["frustration"]),
                 "--root", root]) == 0
    run_table = pd.concat([windows("flow", seed=5), windows("frustration", seed=6, t0=600)], ignore_index=True)
    run_table.insert(3, "role", np.where(run_table["block"] == 1, "test", "calibration"))   # as in flowml run
    run_table["ecg_rejected_pct"] = 0.0
    run_table.loc[0, "faa"] = np.nan
    run_path = tmp_path / "windows.csv"
    run_table.to_csv(run_path, index=False)

    out = tmp_path / "detect_flow.json"
    assert main(["to-json", "--windows", str(run_path), "--for", "detect", "--role", "test", "--state", "flow",
                 "--out", str(out)]) == 0
    assert "6 windows (6 flow) for /detect" in capsys.readouterr().out
    body = json.loads(out.read_text())
    assert len(body["windows"]) == 6
    assert not {"state", "block", "role"} & set(body["windows"][0])                # no answers in the request
    assert {"t_start_s", "ecg_rejected_pct", *FEATURES} <= set(body["windows"][0])

    cal = tmp_path / "cal.json"
    assert main(["to-json", "--windows", str(run_path), "--for", "calibrate", "--role", "calibration",
                 "--out", str(cal)]) == 0
    cal_rows = json.loads(cal.read_text())["windows"]
    assert len(cal_rows) == 12 and cal_rows[0]["faa"] is None and {"state", "block"} <= set(cal_rows[0])

    # the service gives the same numbers as flowml detect on the same windows
    sel = run_table[(run_table.role == "test") & (run_table.state == "flow")].drop(columns=["state", "role"])
    sel.to_csv(tmp_path / "sel.csv", index=False)
    assert main(["detect", "--person", "sub-97", "--windows", str(tmp_path / "sel.csv"),
                 "--out", str(tmp_path / "det.csv"), "--root", root]) == 0
    direct = pd.read_csv(tmp_path / "det.csv")
    service._cache.clear()
    monkeypatch.setenv("FLOWML_REGISTRY", root)
    r = TestClient(service.app).post("/detectors/sub-97/detect", json=body)
    assert r.status_code == 200, r.text
    res = pd.DataFrame(r.json()["results"])
    assert np.allclose(res.p_flow, direct.p_flow) and list(res.label) == list(direct.label)


def test_to_json_input_errors(tmp_path, tables, capsys):
    out = str(tmp_path / "x.json")
    assert main(["to-json", "--windows", str(tables["flow"]), "--for", "detect", "--role", "test", "--out", out]) == 2
    assert "no 'role' column" in capsys.readouterr().err
    assert main(["to-json", "--windows", str(tables["flow"]), "--for", "detect", "--state", "frustration",
                 "--out", out]) == 2
    assert "no windows left" in capsys.readouterr().err
    nostate = tmp_path / "nostate.csv"
    pd.read_csv(tables["flow"]).drop(columns="state").to_csv(nostate, index=False)
    assert main(["to-json", "--windows", str(nostate), "--for", "calibrate", "--out", out]) == 2
    assert "needs a 'state' column" in capsys.readouterr().err
    pd.DataFrame({"hr_mean": [70.0]}).to_csv(tmp_path / "few.csv", index=False)
    assert main(["to-json", "--windows", str(tmp_path / "few.csv"), "--for", "detect", "--out", out]) == 2
    assert "lacks 31 feature column(s)" in capsys.readouterr().err
