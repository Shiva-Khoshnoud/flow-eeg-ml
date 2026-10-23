"""Fold-wise microstate features for every 30-s chunk (no leakage).

For each of the 5 cross-validation folds (grouped by participant), maps are built from the
training participants only (individual maps -> per-state group maps -> combined maps) and named
A-F like the reference maps (paper letters). Every chunk of every participant is then described
with those maps: GEV, mean duration, occurrence and coverage of maps A-F (24 features), plus the
total GEV of each state's map set (fit_boredom, fit_flow, fit_frustration).

Needs data/processed/microstate_individual_maps.pkl and the reference maps; both are written by
scripts/microstate_maps.py. Output: data/processed/ml_features_python.parquet

    python scripts/microstate_features.py
"""
import pickle
import time

import mne
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from flowml.config import PROJECT_ROOT, load_config
from flowml.microstates import load_segment_raws
from flowml.ml_features import chunk_features, chunk_iter, fold_templates
from flowml.segments import load_segments


def main():
    mne.set_log_level("ERROR")
    cfg = load_config()
    fc, seed = cfg["features"], cfg["cv"]["seed"]
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    seg = load_segments(cfg, with_eeg_only=True)
    subs = sorted(seg["subject"].unique())
    indiv, info = pickle.load(open(out / "microstate_individual_maps.pkl", "rb"))
    ref = np.load(PROJECT_ROOT / fc["template_file"])
    names = [str(n) for n in ref["names"]]
    folds = list(GroupKFold(n_splits=cfg["cv"]["n_splits"]).split(subs, groups=subs))
    templ = {}
    for f, (tr, _) in enumerate(folds):
        comb, per, rmin = fold_templates(indiv, [subs[i] for i in tr], info, fc, ref["combined"], seed)
        templ[f] = (comb, per)
        print(f"fold {f}: lowest |r| of a fold map to its reference map {rmin:.2f}", flush=True)
    rows, t0 = [], time.time()
    for s in subs:
        raws = load_segment_raws(s, seg, cfg)
        test_fold = next(k for k, (_, te) in enumerate(folds) if subs.index(s) in te)
        for fold, (comb, per) in templ.items():
            for state, c, X in chunk_iter(raws, fc["chunk_s"]):
                rows.append({"subject": s, "state": state, "chunk": c, "fold": fold, "is_test": fold == test_fold,
                             **chunk_features(X, comb, per, names, fc, raws[state].info["sfreq"])})
        print(f"sub-{s:02d} done ({time.time() - t0:.0f} s)", flush=True)
    pd.DataFrame(rows).to_parquet(out / "ml_features_python.parquet")


if __name__ == "__main__":
    main()
