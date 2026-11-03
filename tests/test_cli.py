import numpy as np
import pandas as pd
import pytest

from flowml.cli import main
from flowml.detector import FEATURES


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
