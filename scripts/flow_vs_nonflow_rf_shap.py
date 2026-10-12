"""Flow vs non-flow: tuned random forest + SHAP feature selection (Shiva, 2026-10-09).

Data: the undersampled, within-participant-normalised 24 microstate features (Python pipeline,
40 participants), exactly as in flow_vs_nonflow_undersampled.py.
Model (inside every outer fold, see src/flowml/rf_shap.py):
  grid search over 5 RF hyperparameters (inner GroupKFold(3) by participant)
  -> SHAP ranking on the training participants -> keep top k = 8 -> refit -> predict test.
Permutation test: the 'flow' label is moved to a random one of each person's 3 segments, then
undersampling and the whole nested procedure are repeated (default 50 times; slow).
Also saves a descriptive SHAP summary plot (forest fit on all data; not a performance estimate).

    python scripts/flow_vs_nonflow_rf_shap.py                 # main run + 50 permutations
    python scripts/flow_vs_nonflow_rf_shap.py --n-perm 0      # main run + plot only (~10 min)
"""
import argparse
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier

from flowml.config import PROJECT_ROOT, load_config
from flowml.ml_features import add_flow_label, microstate_columns, normalize_within_subject, undersample_nonflow
from flowml.rf_shap import run_rf_shap_cv

warnings.filterwarnings("ignore")
K = 8


def shap_plot(data, cols, folds, path, seed):
    """Descriptive SHAP summary: forest with the most frequent best parameters, fit on all chunks."""
    d = data[data["fold"] == 0]  # every chunk appears once in fold 0 (train + test)
    names = ["n_estimators", "max_depth", "min_samples_leaf", "max_features", "max_samples"]
    combo = folds[names].astype(str).value_counts().index[0]  # most frequent best combination

    def clean(name, v):
        if v in ("None", "nan"):
            return None
        if name in ("n_estimators", "max_depth", "min_samples_leaf"):
            return int(float(v))
        return v if v == "sqrt" else float(v)
    conv = {n: clean(n, v) for n, v in zip(names, combo)}
    rf = RandomForestClassifier(random_state=seed, **conv).fit(d[cols].to_numpy(), d["target"].to_numpy())
    sv = shap.TreeExplainer(rf).shap_values(d[cols].to_numpy(), check_additivity=False)
    pos = list(rf.classes_).index("flow")
    sv = sv[pos] if isinstance(sv, list) else sv[..., pos]
    shap.summary_plot(sv, d[cols], show=False, max_display=24)
    plt.title("SHAP values for 'flow' (descriptive, all participants)")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=50)
    ap.add_argument("--n-jobs", type=int, default=-1, help="CPU cores for the grid search (-1 = all)")
    args = ap.parse_args()

    cfg = load_config()
    seed = cfg["cv"]["seed"]
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    cols = microstate_columns(list("ABCDEF"))
    feat = add_flow_label(normalize_within_subject(pd.read_parquet(out / "ml_features_python.parquet"), cols))
    data = undersample_nonflow(feat, seed=seed)

    t = time.time()
    s, pred, auc, folds = run_rf_shap_cv(data, cols, k=K, seed=seed, n_jobs=args.n_jobs)
    print(f"main run {time.time() - t:.0f} s | chunk bacc {s['bacc_mean']:.3f} (sd {s['bacc_sd']:.3f}) "
          f"AUC {auc:.3f} n={s['n_subjects']}", flush=True)
    print(folds[["fold", "inner_bacc", "n_estimators", "max_depth", "min_samples_leaf", "max_features",
                 "max_samples", "selected"]].to_string(index=False))
    folds.to_csv(out / "rf_shap_folds.csv", index=False)
    pred.to_csv(out / "rf_shap_predictions.csv", index=False)
    shap_plot(data, cols, folds, PROJECT_ROOT / "reports" / "shap_summary_flow_vs_nonflow.png", seed)

    res = {"k": K, "chunk_bacc": s["bacc_mean"], "chunk_bacc_sd": s["bacc_sd"], "auc": auc, "n": s["n_subjects"]}
    if args.n_perm:
        rng, null = np.random.default_rng(seed + 1), []
        for i in range(args.n_perm):
            fake = {sub: rng.choice(["boredom", "flow", "frustration"]) for sub in feat["subject"].unique()}
            f2 = feat.copy()
            f2["target"] = np.where(f2["state"].to_numpy() == f2["subject"].map(fake).to_numpy(), "flow", "non-flow")
            null.append(run_rf_shap_cv(undersample_nonflow(f2, seed=seed + 2 + i), cols, k=K, seed=seed,
                                       n_jobs=args.n_jobs)[0]["bacc_mean"])
            print(f"permutation {i + 1}/{args.n_perm}: {null[-1]:.3f}", flush=True)
            pd.Series(null, name="null_bacc").to_csv(out / "rf_shap_null.csv", index=False)
        null = np.array(null)
        res.update(n_perm=args.n_perm, null_mean=null.mean(), null_95th=np.percentile(null, 95),
                   p=(1 + (null >= s["bacc_mean"]).sum()) / (1 + args.n_perm))
    pd.DataFrame([res]).to_csv(out / "rf_shap_results.csv", index=False)
    print(pd.DataFrame([res]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
