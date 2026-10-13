"""Flow vs non-flow with EEGNet on the raw (cleaned) EEG (Branch B, Step 12).

Same participants (Python pipeline, 40), same 5 folds and same undersampled 30-s chunks as the
random-forest analysis (flow_vs_nonflow_rf_shap.py), so the numbers are directly comparable.
Settings: configs/default.yaml -> dl. Details: src/flowml/eegnet.py.

    python scripts/flow_vs_nonflow_eegnet.py --folds 0      # one fold, to check run time
    python scripts/flow_vs_nonflow_eegnet.py                # all 5 folds
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
import torch

from flowml.config import PROJECT_ROOT, load_config
from flowml.eegnet import EEGNet, load_subject_chunks, n_parameters, run_eegnet_cv
from flowml.ml_features import add_flow_label, undersample_nonflow
from flowml.segments import load_segments

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="run only these folds")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for PyTorch")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    cfg = load_config()
    seed = cfg["cv"]["seed"]
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    (out / "eegnet").mkdir(exist_ok=True)

    # same folds and same undersampled chunks as the microstate / random-forest analyses
    feat = add_flow_label(pd.read_parquet(out / "ml_features_python.parquet"))
    kept = undersample_nonflow(feat, seed=seed)
    kept = kept[kept["fold"] == 0][["subject", "state", "chunk", "target"]]
    folds = {f: sorted(g.loc[g["is_test"], "subject"].unique()) for f, g in feat.groupby("fold")}

    t = time.time()
    seg = load_segments(cfg, with_eeg_only=True)
    X, M = [], []
    for s in sorted(kept["subject"].unique()):
        x, m = load_subject_chunks(s, seg, cfg)
        sel = m.merge(kept, on=["subject", "state", "chunk"], how="left")["target"].notna().to_numpy()
        X.append(x[sel]); M.append(m[sel])
    chunks = np.concatenate(X)
    meta = pd.concat(M, ignore_index=True).merge(kept, on=["subject", "state", "chunk"], how="left")
    print(f"loaded {len(meta)} chunks {chunks.shape[1:]} from {meta.subject.nunique()} participants "
          f"in {time.time() - t:.0f} s | classes {meta.target.value_counts().to_dict()}", flush=True)
    print(f"EEGNet trainable weights: {n_parameters(EEGNet(chunks.shape[1], 512))}", flush=True)

    s, pred, auc, fold_tab, hist, models = run_eegnet_cv(chunks, meta, folds, cfg, seed=seed,
                                                         only_folds=args.folds,
                                                         log=lambda m: print(m, flush=True))
    tag = "" if args.folds is None else "_folds" + "-".join(map(str, args.folds))
    pred.to_csv(out / f"eegnet_predictions{tag}.csv", index=False)
    fold_tab.to_csv(out / f"eegnet_folds{tag}.csv", index=False)
    hist.to_csv(out / f"eegnet_history{tag}.csv", index=False)
    for f, m in models.items():
        torch.save(m.state_dict(), out / "eegnet" / f"eegnet_fold{f}.pt")
    res = {"chunk_bacc": s["bacc_mean"], "chunk_bacc_sd": s["bacc_sd"], "auc": auc, "n": s["n_subjects"],
           "folds": "all" if args.folds is None else tag}
    pd.DataFrame([res]).to_csv(out / f"eegnet_results{tag}.csv", index=False)
    print(fold_tab.round(3).to_string(index=False))
    print(pd.DataFrame([res]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
