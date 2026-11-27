"""Within-person flow vs frustration on 10-s windows, three classifiers compared (2026-10-27).

Same blocks and folds as scripts/within_person.py (three 60-s blocks per segment with 30-s gaps; train
on 2 + 2 blocks, test on the held-out 1 + 1, 9 combinations), but every block is cut into six 10-s
windows, so each model is trained on 24 windows instead of 4 blocks.

Features per 10-s window (src/flowml/within_person.py, src/flowml/spectral.py):
  heart + breathing (6): mean heart rate, SD of heart rate, RMSSD, mean breathing rate and breathing
                         amplitude (on the window); breathing-rate variability on the surrounding 30 s
                         (kept inside the block). Breathing amplitude added 2026-10-27.
  EEG (26): relative theta/alpha/beta power, frontal-midline theta, frontal alpha asymmetry, aperiodic
            exponent, permutation entropy and Lempel-Ziv complexity; temporal electrodes left out
Classifiers (fixed settings, no tuning; standardisation learned on the training windows only):
  logistic regression (C = 0.1), SVM with RBF kernel (C = 1), random forest (300 trees)
Scores per participant:
  paired accuracy  test-window scores averaged per block; is the flow block ranked above the
                   frustration block? (comparable with the 60-s analysis)
  window AUC       how well the 12 single test windows (6 flow, 6 frustration) are ranked
Group tests: Wilcoxon signed-rank vs 0.5, and SVM / random forest vs logistic regression (paired).

Needs the raw recordings with ECG and RP (BrainVision files, or the combined EEGLAB recordings of
participants 36, 43, 44) and the clean EEG .fif files.
Outputs: data/processed/within_person_windows.parquet, within_person_10s_scores.csv,
within_person_10s_summary.csv; MLflow experiment 'within-person-10s' (--no-mlflow switches it off).

    python scripts/within_person_10s.py            # build the window features and compare
    python scripts/within_person_10s.py --reuse    # reuse the saved window features
"""
import argparse
import time
import warnings

import mne
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from flowml.config import PROJECT_ROOT, load_config
from flowml.physio import load_physio_segments
from flowml.segments import load_segments
from flowml.spectral import feature_names, window_features
from flowml.tracking import metric_key, track_run
from flowml.within_person import BLOCKS, WIN_PHYSIO, WIN_S, window_physio, window_scores

warnings.filterwarnings("ignore")
STATES = ("flow", "frustration")
CLASSIFIERS = ["logreg", "svm_rbf", "random_forest"]
EEG = [c for c in feature_names() if not c.endswith("_temporal")]


def build_windows(cfg, out):
    seg = load_segments(cfg, with_eeg_only=True)
    seg = seg[seg["state"].isin(STATES)]
    rows, t0 = [], time.time()
    for s in sorted(seg["subject"].unique()):
        g = seg[seg["subject"] == s]
        phys = load_physio_segments(s, g, cfg)
        raw = mne.io.read_raw_fif(out / f"sub-{s:02d}_clean_raw.fif", preload=True, verbose="error").pick("eeg")
        X, sf = raw.get_data(), raw.info["sfreq"]
        for _, r in g.iterrows():
            ecg, rsp, sf_p = phys[r.state]
            for p in window_physio(ecg, rsp, sf_p):
                e0 = int((r.start_min * 60 + BLOCKS[p["block"]][0] + p["window"] * WIN_S) * sf)
                rows.append({"subject": s, "period": r.state, "start_min": r.start_min, **p,
                             **window_features(X[:, e0:e0 + int(WIN_S * sf)], raw.ch_names, sf)})
        print(f"sub-{s:02d} done ({time.time() - t0:.0f} s)", flush=True)
    return pd.DataFrame(rows)


def p_above(x):
    x = x - 0.5
    return wilcoxon(x, alternative="greater").pvalue if (x != 0).any() else 1.0


def p_diff(a, b):
    d = a - b
    return wilcoxon(d).pvalue if (d != 0).any() else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true", help="use the saved within_person_windows.parquet")
    ap.add_argument("--no-mlflow", action="store_true", help="do not record this run with MLflow")
    args = ap.parse_args()
    cfg = load_config()
    seed = cfg["cv"]["seed"]
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    if args.reuse:
        win = pd.read_parquet(out / "within_person_windows.parquet")
    else:
        win = build_windows(cfg, out)
        win.to_parquet(out / "within_person_windows.parquet", index=False)
    print(f"{len(win)} windows, {win.subject.nunique()} participants; missing values: "
          f"{int(win[WIN_PHYSIO + EEG].isna().sum().sum())}", flush=True)

    sets = {"physio": WIN_PHYSIO, "EEG": EEG, "physio + EEG": WIN_PHYSIO + EEG}
    rows, t0 = [], time.time()
    for s, d in win.groupby("subject"):
        st = d.groupby("period")["start_min"].first()
        for name, cols in sets.items():
            for clf in CLASSIFIERS:
                paired, auc = window_scores(d.reset_index(drop=True), cols, clf, STATES, seed)
                rows.append({"subject": s, "features": name, "classifier": clf,
                             "flow_first": bool(st["flow"] < st["frustration"]),
                             "paired_acc": paired, "window_auc": auc})
    sc = pd.DataFrame(rows)
    sc.to_csv(out / "within_person_10s_scores.csv", index=False)
    print(f"models fitted in {time.time() - t0:.0f} s", flush=True)

    summ = []
    for (name, clf), g in sc.groupby(["features", "classifier"], sort=False):
        ref = sc[(sc.features == name) & (sc.classifier == "logreg")].set_index("subject").paired_acc
        cur = g.set_index("subject").paired_acc
        ff, fs = g[g.flow_first], g[~g.flow_first]
        summ.append({"features": name, "classifier": clf, "n_features": len(sets[name]),
                     "paired_acc": g.paired_acc.mean(), "p_vs_chance": p_above(g.paired_acc),
                     "n_people_above_chance": int((g.paired_acc > 0.5).sum()),
                     "paired_flow_first": ff.paired_acc.mean(), "paired_flow_second": fs.paired_acc.mean(),
                     "window_auc": g.window_auc.mean(), "p_window_auc_vs_chance": p_above(g.window_auc),
                     "p_vs_logreg": np.nan if clf == "logreg" else p_diff(cur, ref.loc[cur.index])})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "within_person_10s_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string(index=False))

    params = {"window_s": WIN_S, "blocks_s": "; ".join(f"{a}-{b}" for a, b in BLOCKS),
              "train_test": "2+2 / 1+1 blocks (24 / 12 windows), 9 folds",
              "classifiers": "logreg C=0.1; svm_rbf C=1; random_forest 300 trees",
              "physio_features": ", ".join(WIN_PHYSIO), "n_eeg_features": len(EEG),
              "exclude_regions": "temporal", "n_participants": win.subject.nunique(),
              "reused_windows": args.reuse, "seed": seed}
    with track_run("within-person-10s", "10s_windows", params, enabled=not args.no_mlflow) as run:
        for _, r in summ.iterrows():
            k = f"{metric_key(r.features)}_{r.classifier}"
            run.log_metrics({f"{k}_paired_acc": r.paired_acc, f"{k}_p_vs_chance": r.p_vs_chance,
                             f"{k}_n_above_chance": r.n_people_above_chance,
                             f"{k}_paired_flow_first": r.paired_flow_first,
                             f"{k}_paired_flow_second": r.paired_flow_second,
                             f"{k}_window_auc": r.window_auc, f"{k}_p_vs_logreg": r.p_vs_logreg})
        run.log_files([out / "within_person_10s_scores.csv", out / "within_person_10s_summary.csv"])


if __name__ == "__main__":
    main()
