"""Flow vs non-flow with heart + respiration features, alone and together with the 24 EEG
microstate features (Shiva, 2026-10-12).

Same participants, folds and undersampled 30-s chunks as the RF / EEGNet analyses.
Every feature is z-scored within participant (no labels); missing values (chunks with too few
clean beats) become the participant's mean (0 after z-scoring).
Feature sets: physio (6 ECG + 3 respiration = 9)  and  physio + EEG microstates (9 + 24 = 33).
Models: logistic regression (C tuned in inner CV) and random forest. Also writes the mean of
each physio feature per state (raw units) for interpretation and the session-order caveat.

    python scripts/flow_vs_nonflow_physio.py
"""
import warnings

import pandas as pd

from flowml.classify import run_chunk_cv
from flowml.config import PROJECT_ROOT, load_config
from flowml.ml_features import add_flow_label, microstate_columns, normalize_within_subject, undersample_nonflow
from flowml.physio import PHYSIO_FEATURES

warnings.filterwarnings("ignore")


def main():
    cfg = load_config()
    seed = cfg["cv"]["seed"]
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    eeg_cols = microstate_columns(list("ABCDEF"))
    ms = pd.read_parquet(out / "ml_features_python.parquet")
    phys = pd.read_parquet(out / "physio_features.parquet")

    by_state = phys.groupby(["subject", "state"])[PHYSIO_FEATURES].mean().groupby("state").agg(["mean", "std"])
    by_state.to_csv(out / "physio_by_state.csv")
    print("physio features per state (mean of participant means; raw units):")
    print(phys.groupby(["subject", "state"])[PHYSIO_FEATURES].mean().groupby("state").mean().round(2).T)

    feat = ms.merge(phys[["subject", "state", "chunk"] + PHYSIO_FEATURES], on=["subject", "state", "chunk"],
                    how="left")
    print(f"chunks without physio values: {feat[PHYSIO_FEATURES].isna().any(axis=1).sum() // 5} of "
          f"{len(feat) // 5}")
    feat = add_flow_label(normalize_within_subject(feat, eeg_cols + PHYSIO_FEATURES))
    data = undersample_nonflow(feat, seed=seed)

    rows = []
    for name, cols in [("physio (ECG + resp)", PHYSIO_FEATURES), ("physio + EEG microstates", PHYSIO_FEATURES + eeg_cols)]:
        for kind in ["logreg", "rf"]:
            s, pred, auc = run_chunk_cv(data, cols, kind, seed=seed)
            tag = "physio" if len(cols) == len(PHYSIO_FEATURES) else "physio_eeg"
            pred.to_csv(out / f"physio_predictions_{tag}_{kind}.csv", index=False)
            rows.append({"features": name, "n_features": len(cols), "model": kind, "chunk_bacc": s["bacc_mean"],
                         "chunk_bacc_sd": s["bacc_sd"], "auc": auc, "n": s["n_subjects"]})
            print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "physio_results.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
