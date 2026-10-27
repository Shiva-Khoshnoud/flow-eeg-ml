"""Experiment tracking with MLflow (2026-10-23).

Every tracked script wraps its analysis in `track_run(...)`. Each run records:
  * the settings given by the script (params) and the full configs/default.yaml (as a file)
  * the script name and the git commit; `git_dirty = True` marks code with uncommitted changes
  * the results (metrics) and output files (artifacts) the script passes on

Storage (both in the project folder, both git-ignored):
  mlflow.db   the run database (settings, results, tags)
  mlruns/     the files of every run (CSV tables, figures, models)

View the runs:   mlflow ui --backend-store-uri sqlite:///mlflow.db   ->  http://127.0.0.1:5000
Scripts accept --no-mlflow; `track_run(enabled=False)` then returns a recorder that does nothing.
"""
import contextlib
import re
import subprocess
import sys
from pathlib import Path

from flowml.config import PROJECT_ROOT

DB_FILE = "mlflow.db"
ARTIFACT_DIR = "mlruns"


def tracking_uri(root=PROJECT_ROOT):
    return "sqlite:///" + (Path(root) / DB_FILE).resolve().as_posix()


def metric_key(text):
    """'physio + EEG' -> 'physio_eeg' (MLflow keys: letters, digits, _ - . / and spaces only)."""
    return re.sub(r"[^0-9a-z]+", "_", str(text).lower()).strip("_")


def git_info(root=PROJECT_ROOT):
    """(commit hash, has uncommitted changes); ('unknown', None) outside a git repository."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                                check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                                capture_output=True, text=True, check=True).stdout.strip()
        return commit, bool(status)
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None


class Recorder:
    """What a tracked script uses inside `with track_run(...) as run:`."""

    def __init__(self, mlflow_run=None):
        self.run = mlflow_run

    @property
    def run_id(self):
        return self.run.info.run_id if self.run else None

    def log_params(self, params):
        if self.run:
            import mlflow
            mlflow.log_params({k: str(v) for k, v in params.items()})

    def log_metrics(self, metrics, step=None):
        """Numbers only; NaN values are skipped."""
        if self.run:
            import mlflow
            clean = {k: float(v) for k, v in metrics.items() if v is not None and v == v}
            mlflow.log_metrics(clean, step=step)

    def log_history(self, history, step_col, columns, prefix=""):
        """One curve per column (e.g. loss per epoch): `history` is a DataFrame."""
        if self.run:
            from mlflow import MlflowClient
            from mlflow.entities import Metric
            import time
            t = int(time.time() * 1000)
            ms = [Metric(prefix + c, float(r[c]), t, int(r[step_col]))
                  for _, r in history.iterrows() for c in columns if r[c] == r[c]]
            client = MlflowClient()
            for i in range(0, len(ms), 1000):
                client.log_batch(self.run_id, metrics=ms[i:i + 1000])

    def log_files(self, paths, folder=None):
        """Copy output files into the run (missing files are skipped)."""
        if self.run:
            import mlflow
            for p in paths:
                if Path(p).exists():
                    mlflow.log_artifact(str(p), artifact_path=folder)


@contextlib.contextmanager
def track_run(experiment, run_name, params=None, enabled=True, root=PROJECT_ROOT,
              config_file=PROJECT_ROOT / "configs" / "default.yaml"):
    """Start an MLflow run in `experiment`; yields a Recorder. With enabled=False nothing is recorded."""
    if not enabled:
        yield Recorder()
        return
    import mlflow
    mlflow.set_tracking_uri(tracking_uri(root))
    exp = mlflow.get_experiment_by_name(experiment)
    exp_id = exp.experiment_id if exp else mlflow.create_experiment(
        experiment, artifact_location=(Path(root) / ARTIFACT_DIR / metric_key(experiment)).resolve().as_uri())
    commit, dirty = git_info(root)
    with mlflow.start_run(experiment_id=exp_id, run_name=run_name) as r:
        mlflow.set_tags({"script": Path(sys.argv[0]).name, "git_commit": commit, "git_dirty": str(dirty)})
        rec = Recorder(r)
        rec.log_params(params or {})
        rec.log_files([config_file], folder="config")
        yield rec
    print(f"MLflow: run '{run_name}' saved in experiment '{experiment}' (id {r.info.run_id})", flush=True)
