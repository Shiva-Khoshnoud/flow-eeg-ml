import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from flowml.detector import FEATURES, detect, load_detector


def windows(state, n=12, seed=0, t0=0.0):
    """Plausible synthetic windows; heart rate separates the states."""
    rng = np.random.default_rng(seed)
    w = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    w["hr_mean"] = 70 + rng.normal(size=n) + (4 if state == "flow" else 0)
    w["rsp_rate"] = 15 + rng.normal(size=n)
    w["t_start_s"] = t0 + 10.0 * np.arange(n)
    w["state"], w["block"] = state, np.arange(n) // 6
    return w


def records(df):
    return df.astype(object).where(df.notna(), None).to_dict(orient="records")


@pytest.fixture
def client(tmp_path, monkeypatch):
    import flowml.service as service
    monkeypatch.setenv("FLOWML_REGISTRY", str(tmp_path))
    service._cache.clear()
    return TestClient(service.app)


def test_health(client, tmp_path):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["registry"] == str(tmp_path)


def test_calibrate_info_detect_round_trip(client, tmp_path):
    cal = pd.concat([windows("flow", seed=1), windows("frustration", seed=2, t0=600)], ignore_index=True)
    r = client.post("/detectors/sub-90/calibrate", json={"windows": records(cal)})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["registered_version"] == 1 and body["n_windows"] == {"flow": 12, "frustration": 12}
    assert body["quality_check"]["cv_folds"] == 4

    r = client.get("/detectors/sub-90")
    assert r.status_code == 200 and r.json()["versions"][0]["tags"]["source"] == "service"

    new = pd.concat([windows("flow", n=6, seed=3, t0=1200), windows("frustration", n=6, seed=4, t0=1300)],
                    ignore_index=True).drop(columns=["state", "block"])
    new.loc[2, "rsp_rate"] = 55                                       # one implausible window
    r = client.post("/detectors/sub-90/detect", json={"windows": records(new.sample(frac=1, random_state=0))})
    assert r.status_code == 200, r.text
    res = pd.DataFrame(r.json()["results"])
    assert r.json()["version"] == 1 and list(res.t_start_s) == sorted(new.t_start_s)   # time order
    direct = detect(load_detector("sub-90", root=tmp_path), new)        # same numbers as the library
    assert np.allclose(res.p_flow, direct.p_flow) and np.allclose(res.p_flow_smooth, direct.p_flow_smooth)
    assert list(res.label) == list(direct.label)
    assert res.loc[2, "flagged"] and "breathing rate 55/min" in res.loc[2, "signal_flags"]
    assert r.json()["flags"]["windows"] == 12


def test_missing_values_come_back_as_null(client):
    cal = pd.concat([windows("flow", seed=1), windows("frustration", seed=2)], ignore_index=True)
    assert client.post("/detectors/sub-91/calibrate", json={"windows": records(cal)}).status_code == 200
    new = windows("flow", n=3, seed=5).drop(columns=["state", "block"])
    new.loc[0, "faa"] = np.nan
    r = client.post("/detectors/sub-91/detect", json={"windows": records(new)})
    assert r.status_code == 200 and "1 feature value(s) missing" in r.json()["results"][0]["signal_flags"]


def test_errors_are_clear(client):
    w = records(windows("flow", n=3))
    assert client.get("/detectors/sub-99").status_code == 404
    r = client.post("/detectors/sub-99/detect", json={"windows": w})
    assert r.status_code == 404 and "no detector for sub-99" in r.json()["detail"]
    r = client.post("/detectors/bad%20id'/detect", json={"windows": w})
    assert r.status_code == 422 and "person id" in r.json()["detail"]
    r = client.post("/detectors/sub-99/calibrate", json={"windows": [{"hr_mean": 70}]})
    assert r.status_code == 422 and "missing 31 feature(s)" in r.json()["detail"]
    r = client.post("/detectors/sub-99/calibrate", json={"windows": records(windows("flow"))})
    assert r.status_code == 422 and "calibration failed" in r.json()["detail"]      # no frustration windows
    bad = windows("flow", n=2)
    bad["hr_mean"] = bad["hr_mean"].astype(object)
    bad.loc[0, "hr_mean"] = "fast"
    r = client.post("/detectors/sub-99/calibrate", json={"windows": records(bad)})
    assert r.status_code == 422 and "must be numbers" in r.json()["detail"]
    r = client.post("/detectors/sub-99/calibrate", json={"windows": [], "register": False})
    assert r.status_code == 422 and "no windows" in r.json()["detail"]


def test_infinite_values_and_newline_in_person_id_are_rejected(client):
    import json
    w = records(windows("flow", n=2))
    w[0]["hr_mean"] = float("inf")                 # json.dumps writes Infinity, which the parser accepts
    r = client.post("/detectors/sub-99/calibrate", content=json.dumps({"windows": w}),
                    headers={"content-type": "application/json"})
    assert r.status_code == 422 and "finite" in r.json()["detail"]
    r = client.post("/detectors/sub-99%0A/calibrate", json={"windows": records(windows("flow", n=2))})
    assert r.status_code == 422 and "person id" in r.json()["detail"]
