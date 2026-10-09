"""Flow vs non-flow from the 24 within-participant-normalised microstate features (Python pipeline).

Decisions (Shiva, 2026-10-09): binary task only; features normalised within each participant;
only the 24 shared-map features; Python-pipeline data; decision threshold 0.5.

    python scripts/flow_vs_nonflow.py            (needs data/processed/ml_features_python.parquet,
                                                  made by scripts/microstate_features.py python)
Writes data/processed/flow_vs_nonflow_results.csv and _permutation.csv.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from flowml.classify import run_binary_cv
from flowml.config import PROJECT_ROOT, load_config
from flowml.evaluate import summary
from flowml.ml_features import add_flow_label, microstate_columns, normalize_within_subject
from flowml.segments import load_segments

warnings.filterwarnings("ignore")
N_PERM = 200


def time_baseline_binary(seg, n_splits):
    """Flow vs non-flow from timing only (order in session and start minute)."""
    seg = seg.copy()
    seg["order"] = seg.groupby("subject")["start_min"].rank()
    seg["target"] = np.where(seg["state"] == "flow", "flow", "non-flow")
    X, y, g = seg[["order", "start_min"]].to_numpy(float), seg["target"].to_numpy(), seg["subject"].to_numpy()
    y_pred = np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits).split(X, y, g):
        m = LogisticRegression(class_weight="balanced").fit(X[tr], y[tr])
        y_pred[te] = m.predict(X[te])
    return summary(pd.DataFrame({"subject": g, "y_true": y, "y_pred": y_pred}), labels=["flow", "non-flow"])


def main():
    cfg = load_config()
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    cols = microstate_columns(list("ABCDEF"))
    feat = pd.read_parquet(out / "ml_features_python.parquet")
    feat = add_flow_label(normalize_within_subject(feat, cols))

    rows = []
    tb = time_baseline_binary(load_segments(cfg, with_eeg_only=True), cfg["cv"]["n_splits"])
    rows.append({"inputs": "time only", "model": "logreg", "segment_bacc": tb["bacc_mean"], "segment_sd": tb["bacc_sd"],
                 "chunk_bacc": np.nan, "auc": np.nan, "n": tb["n_subjects"]})
    for kind in ["logreg", "rf"]:
        sg, ch, seg_pred, auc = run_binary_cv(feat, cols, kind)
        rows.append({"inputs": "24 normalised microstate features", "model": kind, "segment_bacc": sg["bacc_mean"],
                     "segment_sd": sg["bacc_sd"], "chunk_bacc": ch["bacc_mean"], "auc": auc, "n": sg["n_subjects"]})
        seg_pred.to_csv(out / f"flow_vs_nonflow_predictions_{kind}.csv", index=False)
    res = pd.DataFrame(rows)

    # permutation test: within each participant, move the 'flow' label to a random one of their 3 segments
    rng = np.random.default_rng(cfg["cv"]["seed"])
    perm_rows = []
    for kind in ["logreg", "rf"]:
        obs = res.loc[res["model"].eq(kind) & res["inputs"].ne("time only"), "segment_bacc"].iloc[0]
        null = []
        for _ in range(N_PERM):
            new_flow = {s: rng.choice(["boredom", "flow", "frustration"]) for s in feat["subject"].unique()}
            f2 = feat.copy()
            f2["target"] = np.where(f2["state"].to_numpy() == f2["subject"].map(new_flow).to_numpy(), "flow", "non-flow")
            null.append(run_binary_cv(f2, cols, kind)[0]["bacc_mean"])
        null = np.array(null)
        perm_rows.append({"model": kind, "observed": obs, "null_mean": null.mean(), "null_95th": np.percentile(null, 95),
                          "p": (1 + (null >= obs).sum()) / (1 + N_PERM)})
        print(perm_rows[-1], flush=True)
    perm = pd.DataFrame(perm_rows)
    res.to_csv(out / "flow_vs_nonflow_results.csv", index=False)
    perm.to_csv(out / "flow_vs_nonflow_permutation.csv", index=False)
    print(res.round(3).to_string(index=False))
    print(perm.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
