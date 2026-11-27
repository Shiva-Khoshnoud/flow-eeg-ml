"""Within-person flow vs frustration (calibrate-then-detect; see src/flowml/within_person.py).

Features per 60-s block (selected 2026-10-13): 9 heart + breathing features (LF/HF on the 60-s
block itself; LF is less reliable at this length) and the EEG frequency + complexity features
(src/flowml/spectral.py). Feature sets evaluated: physio, EEG, physio + EEG.

Needs the raw recordings with ECG and RP channels (BrainVision files, or the combined EEGLAB
recordings of participants 36, 43, 44) and the clean EEG .fif files.
Main score per participant: paired accuracy (is p(flow) higher for the held-out flow block than
for the held-out frustration block?). Group tests: Wilcoxon signed-rank vs 0.5, also split by
condition order. Outputs: data/processed/within_person_blocks.parquet, within_person_scores{tag}.csv,
within_person_summary{tag}.csv

Main analysis (2026-10-14): temporal EEG features (FT9/10, T7/8, TP9/10) are left out by default,
because they can contain muscle activity. Outputs then carry the suffix _notemporal.

    python scripts/within_person.py                              # main: without temporal features
    python scripts/within_person.py --reuse                      # same, reusing the saved block features
    python scripts/within_person.py --reuse --exclude-regions    # check: all features

Each run is recorded with MLflow (experiment 'within-person'; see src/flowml/tracking.py):
settings, paired accuracy per feature set, and the score and summary tables. --no-mlflow switches
this off.
"""
import argparse
import warnings

import mne
import pandas as pd
from scipy.stats import wilcoxon

from flowml.config import PROJECT_ROOT, load_config
from flowml.physio import PHYSIO_FEATURES, load_physio_segments
from flowml.segments import load_segments
from flowml.spectral import feature_names, window_features
from flowml.tracking import metric_key, track_run
from flowml.within_person import BLOCKS, period_physio_blocks, within_person_scores

warnings.filterwarnings("ignore")
STATES = ("flow", "frustration")


def build_blocks(cfg, out):
    seg = load_segments(cfg, with_eeg_only=True)
    seg = seg[seg["state"].isin(STATES)]
    rows = []
    for s in sorted(seg["subject"].unique()):
        g = seg[seg["subject"] == s]
        phys = load_physio_segments(s, g, cfg)
        raw = mne.io.read_raw_fif(out / f"sub-{s:02d}_clean_raw.fif", preload=True, verbose="error").pick("eeg")
        X, sf = raw.get_data(), raw.info["sfreq"]
        for _, r in g.iterrows():
            ecg, rsp, sf_p = phys[r.state]
            for k, ((a, b), p) in enumerate(zip(BLOCKS, period_physio_blocks(ecg, rsp, sf_p))):
                e0 = int((r.start_min * 60 + a) * sf)
                rows.append({"subject": s, "period": r.state, "start_min": r.start_min, "block": k, **p,
                             **window_features(X[:, e0:e0 + int((b - a) * sf)], raw.ch_names, sf)})
        print(f"sub-{s:02d} done", flush=True)
    return pd.DataFrame(rows)


def p_above_chance(x):
    x = x - 0.5
    return wilcoxon(x, alternative="greater").pvalue if (x != 0).any() else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true", help="use the saved within_person_blocks.parquet")
    ap.add_argument("--exclude-regions", nargs="*", default=["temporal"],
                    help="EEG regions to leave out (default: temporal; give the flag with no value to keep all)")
    ap.add_argument("--no-mlflow", action="store_true", help="do not record this run with MLflow")
    args = ap.parse_args()
    cfg = load_config()
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    if args.reuse:
        blocks = pd.read_parquet(out / "within_person_blocks.parquet")
        blocks = blocks[blocks["period"].isin(STATES)]       # older files also hold other periods
    else:
        blocks = build_blocks(cfg, out)
        blocks.to_parquet(out / "within_person_blocks.parquet", index=False)
    print("missing values:", int(blocks[PHYSIO_FEATURES + feature_names()].isna().sum().sum()))
    eeg = [c for c in feature_names() if not any(c.endswith("_" + r) for r in args.exclude_regions)]
    tag = "".join(f"_no{r}" for r in args.exclude_regions)
    print(f"EEG features used: {len(eeg)}" + (f" (left out: {', '.join(args.exclude_regions)})" if tag else ""))

    sets = {"physio": PHYSIO_FEATURES, "EEG": eeg, "physio + EEG": PHYSIO_FEATURES + eeg}
    rows = []
    for s, d in blocks.groupby("subject"):
        st = d.groupby("period")["start_min"].first()
        for name, cols in sets.items():
            acc, paired = within_person_scores(d, cols, STATES)
            rows.append({"subject": s, "features": name, "flow_first": bool(st["flow"] < st["frustration"]),
                         "block_acc": acc, "paired_acc": paired})
    sc = pd.DataFrame(rows)
    sc.to_csv(out / f"within_person_scores{tag}.csv", index=False)

    # Main score: paired accuracy. It has no threshold, so it is not affected by the known bias of
    # thresholded accuracy with only 4 training blocks (block accuracy is reported for reference).
    summ = []
    for name, g in sc.groupby("features", sort=False):
        ff, fs = g[g.flow_first], g[~g.flow_first]
        summ.append({"features": name, "n_features": len(sets[name]), "paired_acc": g.paired_acc.mean(),
                     "p_vs_chance": p_above_chance(g.paired_acc),
                     "n_people_above_chance": int((g.paired_acc > 0.5).sum()),
                     "n_people_below_chance": int((g.paired_acc < 0.5).sum()),
                     "paired_flow_first": ff.paired_acc.mean(), "paired_flow_second": fs.paired_acc.mean(),
                     "p_flow_first": p_above_chance(ff.paired_acc), "p_flow_second": p_above_chance(fs.paired_acc),
                     "block_acc": g.block_acc.mean()})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / f"within_person_summary{tag}.csv", index=False)
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string(index=False))

    params = {"blocks_s": "; ".join(f"{a}-{b}" for a, b in BLOCKS), "train_test": "2+2 / 1+1, 9 folds",
              "model": "StandardScaler + LogisticRegression", "C": 0.1,
              "exclude_regions": ", ".join(args.exclude_regions) or "none",
              "n_participants": blocks["subject"].nunique(), "reused_blocks": args.reuse,
              **{f"n_features_{metric_key(k)}": len(v) for k, v in sets.items()}}
    with track_run("within-person", tag.strip("_") or "all_features", params, enabled=not args.no_mlflow) as run:
        for _, r in summ.iterrows():
            k = metric_key(r["features"])
            run.log_metrics({f"{k}_paired_acc": r.paired_acc, f"{k}_p_vs_chance": r.p_vs_chance,
                             f"{k}_n_above_chance": r.n_people_above_chance,
                             f"{k}_paired_flow_first": r.paired_flow_first,
                             f"{k}_paired_flow_second": r.paired_flow_second, f"{k}_block_acc": r.block_acc})
        run.log_files([out / f"within_person_scores{tag}.csv", out / f"within_person_summary{tag}.csv"])


if __name__ == "__main__":
    main()
