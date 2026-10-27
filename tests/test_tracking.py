import pandas as pd

from flowml.tracking import metric_key, track_run, tracking_uri


def test_metric_key():
    assert metric_key("physio + EEG") == "physio_eeg"


def test_track_run_records_params_metrics_history_and_files(tmp_path):
    from mlflow import MlflowClient
    out = tmp_path / "result.csv"
    pd.DataFrame({"a": [1]}).to_csv(out, index=False)
    hist = pd.DataFrame({"epoch": [1, 2, 3], "loss": [0.9, 0.7, 0.6]})
    with track_run("unit-test", "run1", {"C": 0.1}, root=tmp_path) as run:
        run.log_metrics({"acc": 0.75, "missing": float("nan")})
        run.log_history(hist, "epoch", ["loss"], prefix="fold0_")
        run.log_files([out, tmp_path / "does_not_exist.csv"])
        run_id = run.run_id
    client = MlflowClient(tracking_uri(tmp_path))
    r = client.get_run(run_id)
    assert r.data.params["C"] == "0.1"
    assert r.data.metrics["acc"] == 0.75 and "missing" not in r.data.metrics
    assert [m.value for m in client.get_metric_history(run_id, "fold0_loss")] == [0.9, 0.7, 0.6]
    files = {f.path for f in client.list_artifacts(run_id)} | {f.path for f in client.list_artifacts(run_id, "config")}
    assert "result.csv" in files and "config/default.yaml" in files
    assert (tmp_path / "mlflow.db").exists()


def test_disabled_run_records_nothing(tmp_path):
    with track_run("unit-test", "off", {"C": 1}, enabled=False, root=tmp_path) as run:
        run.log_metrics({"acc": 1.0})
        assert run.run_id is None
    assert not (tmp_path / "mlflow.db").exists()
