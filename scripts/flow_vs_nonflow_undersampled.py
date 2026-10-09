"""Flow vs non-flow with undersampling instead of class weights (Shiva, 2026-10-09).

Per participant: all flow chunks + the same number of non-flow chunks drawn at random from
the pooled boredom + frustration chunks (one draw, seed from config). Applied to the whole
dataset (training and test). Features: the 24 within-participant-normalised microstate features
(normalised on all of the person's chunks before the draw; no labels used). No class weights.
Scored per chunk: balanced accuracy per participant, averaged; AUC over chunks.
Permutation test: the 'flow' label is moved to a random one of each person's 3 segments, then
the same undersampling and CV are run (200 times).

    python scripts/flow_vs_nonflow_undersampled.py
"""
import warnings

import numpy as np
import pandas as pd

from flowml.classify import run_chunk_cv
from flowml.config import PROJECT_ROOT, load_config
from flowml.ml_features import add_flow_label, microstate_columns, normalize_within_subject, undersample_nonflow

warnings.filterwarnings("ignore")
N_PERM = 200


def main():
    cfg = load_config()
    seed = cfg["cv"]["seed"]
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    cols = microstate_columns(list("ABCDEF"))
    feat = add_flow_label(normalize_within_subject(pd.read_parquet(out / "ml_features_python.parquet"), cols))
    data = undersample_nonflow(feat, seed=seed)
    kept = data[data["fold"] == 0]
    print("chunks kept per class:", kept.groupby("target").size().to_dict(),
          "| non-flow chunks from:", kept[kept["target"] == "non-flow"].groupby("state").size().to_dict())

    rows, rng = [], np.random.default_rng(seed + 1)
    for kind in ["logreg", "rf"]:
        s, pred, auc = run_chunk_cv(data, cols, kind)
        pred.to_csv(out / f"flow_vs_nonflow_undersampled_predictions_{kind}.csv", index=False)
        null = []
        for i in range(N_PERM):
            fake = {sub: rng.choice(["boredom", "flow", "frustration"]) for sub in feat["subject"].unique()}
            f2 = feat.copy()
            f2["target"] = np.where(f2["state"].to_numpy() == f2["subject"].map(fake).to_numpy(), "flow", "non-flow")
            null.append(run_chunk_cv(undersample_nonflow(f2, seed=seed + 2 + i), cols, kind)[0]["bacc_mean"])
        null = np.array(null)
        rows.append({"model": kind, "chunk_bacc": s["bacc_mean"], "chunk_bacc_sd": s["bacc_sd"], "auc": auc,
                     "n": s["n_subjects"], "null_mean": null.mean(), "null_95th": np.percentile(null, 95),
                     "p": (1 + (null >= s["bacc_mean"]).sum()) / (1 + N_PERM)})
        print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "flow_vs_nonflow_undersampled_results.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
