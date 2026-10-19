"""Flow vs frustration with EEGNet on the raw (cleaned) EEG of participants the model never saw.

Data: the flow and frustration segments of the 40 participants (8 + 8 chunks of 30 s each, so the
classes are balanced); each channel is z-scored on the participant's own flow + frustration data.
Same 5 participant folds as the other flow vs frustration analyses. Settings: configs/default.yaml
-> dl; model and training: src/flowml/eegnet.py (early stopping on 20% of the training participants).
Scores per held-out participant: chunk balanced accuracy, paired accuracy (mean p(flow) of the flow
chunks above that of the frustration chunks) and its order-balanced version (mean of the flow-first
and flow-second groups, so a model that only tracks time scores 0.5).

    python scripts/flow_vs_frustration_eegnet.py --folds 0     # one fold, to check run time
    python scripts/flow_vs_frustration_eegnet.py               # all 5 folds
"""
import argparse
import time
import warnings

import numpy as np
import pandas as pd
import torch

from flowml.config import PROJECT_ROOT, load_config
from flowml.eegnet import EEGNet, load_subject_chunks, n_parameters, run_eegnet_cv
from flowml.ml_features import add_flow_label
from flowml.segments import load_segments

warnings.filterwarnings("ignore")
STATES = ["flow", "frustration"]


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

    feat = pd.read_parquet(out / "ml_features_python.parquet")              # for the shared folds
    folds = {f: sorted(g.loc[g["is_test"], "subject"].unique()) for f, g in feat.groupby("fold")}
    seg = load_segments(cfg, with_eeg_only=True)
    seg = seg[seg["state"].isin(STATES)]
    order = seg.assign(o=seg.groupby("subject")["start_min"].rank())
    flow_first = order[order.state == "flow"].set_index("subject")["o"].eq(1).to_dict()

    t = time.time()
    X, M = [], []
    for s in sorted(seg["subject"].unique()):
        x, m = load_subject_chunks(s, seg, cfg)
        X.append(x); M.append(m)
    chunks = np.concatenate(X)
    meta = add_flow_label(pd.concat(M, ignore_index=True))
    print(f"loaded {len(meta)} chunks {chunks.shape[1:]} from {meta.subject.nunique()} participants "
          f"in {time.time() - t:.0f} s | classes {meta.state.value_counts().to_dict()}", flush=True)
    print(f"EEGNet trainable weights: {n_parameters(EEGNet(chunks.shape[1], 512))}", flush=True)

    s, pred, auc, fold_tab, hist, models = run_eegnet_cv(chunks, meta, folds, cfg, seed=seed,
                                                         only_folds=args.folds,
                                                         log=lambda m: print(m, flush=True))
    rows = []
    for subj, g in pred.groupby("subject"):
        pf, pn = g.loc[g.state == "flow", "p_flow"].mean(), g.loc[g.state == "frustration", "p_flow"].mean()
        rows.append({"subject": subj, "flow_first": flow_first[subj],
                     "paired": 1.0 if pf > pn else (0.5 if pf == pn else 0.0)})
    per = pd.DataFrame(rows)
    balanced = (per[per.flow_first].paired.mean() + per[~per.flow_first].paired.mean()) / 2

    tag = "" if args.folds is None else "_folds" + "-".join(map(str, args.folds))
    pred.replace({"non-flow": "frustration"}).to_csv(out / f"eegnet_fvf_predictions{tag}.csv", index=False)
    fold_tab.to_csv(out / f"eegnet_fvf_folds{tag}.csv", index=False)
    hist.to_csv(out / f"eegnet_history{tag}.csv", index=False)
    for f, m in models.items():
        torch.save(m.state_dict(), out / "eegnet" / f"eegnet_fvf_fold{f}.pt")
    res = {"chunk_bacc": s["bacc_mean"], "chunk_bacc_sd": s["bacc_sd"], "auc": auc,
           "paired": per.paired.mean(), "paired_flow_first": per[per.flow_first].paired.mean(),
           "paired_flow_second": per[~per.flow_first].paired.mean(), "paired_order_balanced": balanced,
           "n": s["n_subjects"], "folds": "all" if args.folds is None else tag}
    pd.DataFrame([res]).to_csv(out / f"eegnet_fvf_results{tag}.csv", index=False)
    print(fold_tab.round(3).to_string(index=False))
    print(pd.DataFrame([res]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
