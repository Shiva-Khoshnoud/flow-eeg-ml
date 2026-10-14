"""Within-person flow vs frustration with a block-identity control (see src/flowml/within_person.py).

Features per 60-s block (selected 2026-10-13): 9 heart + breathing features (LF/HF on the 60-s
block itself; LF is less reliable at this length) and the 32 EEG frequency + complexity features
(src/flowml/spectral.py). Feature sets evaluated: physio, EEG, physio + EEG.

Needs data/processed/physio_full/sub-XX.npz (full-session ECG + RP; written by
scripts/physio_full_signals.py) and the clean EEG .fif files.
Main result per participant: paired accuracy(flow vs frustration) - paired accuracy(ctrl_a vs ctrl_b).
Group tests: Wilcoxon signed-rank on that difference, and each accuracy vs 0.5.
Outputs: data/processed/within_person_blocks.parquet, within_person_scores.csv,
within_person_summary.csv

Main analysis (2026-10-14): temporal EEG features (FT9/10, T7/8, TP9/10) are left out by default,
because they can contain muscle activity. Outputs then carry the suffix _notemporal.

    python scripts/within_person.py                              # main: without temporal features
    python scripts/within_person.py --reuse                      # same, reusing the saved block features
    python scripts/within_person.py --reuse --exclude-regions    # check: all features
"""
import argparse
import warnings

import mne
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from flowml.config import PROJECT_ROOT, load_config
from flowml.physio import PHYSIO_FEATURES
from flowml.segments import load_segments
from flowml.spectral import feature_names, window_features
from flowml.within_person import BLOCKS, PERIOD_S, control_periods, period_physio_blocks, within_person_scores

warnings.filterwarnings("ignore")


def build_blocks(cfg, out):
    seg = load_segments(cfg, with_eeg_only=True)
    T = cfg["data"]["session_minutes"]
    rows = []
    for s in sorted(seg["subject"].unique()):
        g = seg[seg["subject"] == s]
        ctrl = control_periods(g, T)
        st = g.set_index("state")["start_min"]
        periods = {"flow": st["flow"], "frustration": st["frustration"], "ctrl_a": ctrl[0], "ctrl_b": ctrl[1]}
        sig = np.load(out / "physio_full" / f"sub-{s:02d}.npz")
        sf_p = float(sig["sfreq"])
        raw = mne.io.read_raw_fif(out / f"sub-{s:02d}_clean_raw.fif", preload=True, verbose="error").pick("eeg")
        X, sf = raw.get_data(), raw.info["sfreq"]
        for name, start in periods.items():
            i0 = int(start * 60 * sf_p)
            ph = period_physio_blocks(sig["ecg"][i0:i0 + int(PERIOD_S * sf_p)].astype(float),
                                      sig["rsp"][i0:i0 + int(PERIOD_S * sf_p)].astype(float), sf_p)
            for k, ((a, b), p) in enumerate(zip(BLOCKS, ph)):
                e0 = int((start * 60 + a) * sf)
                rows.append({"subject": s, "period": name, "start_min": start, "block": k, **p,
                             **window_features(X[:, e0:e0 + int((b - a) * sf)], raw.ch_names, sf)})
        print(f"sub-{s:02d}: control periods {ctrl[0]}-{ctrl[0] + 4} and {ctrl[1]}-{ctrl[1] + 4} min", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true", help="use the saved within_person_blocks.parquet")
    ap.add_argument("--exclude-regions", nargs="*", default=["temporal"],
                    help="EEG regions to leave out (default: temporal; give the flag with no value to keep all)")
    args = ap.parse_args()
    cfg = load_config()
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    if args.reuse:
        blocks = pd.read_parquet(out / "within_person_blocks.parquet")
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
        for name, cols in sets.items():
            fa, fp = within_person_scores(d, cols, ("flow", "frustration"))
            ca, cp = within_person_scores(d, cols, ("ctrl_a", "ctrl_b"))
            rows.append({"subject": s, "features": name, "flow_acc": fa, "flow_paired": fp,
                         "ctrl_acc": ca, "ctrl_paired": cp})
    sc = pd.DataFrame(rows)
    sc.to_csv(out / f"within_person_scores{tag}.csv", index=False)

    # Main score: paired accuracy (is p(flow) higher for the flow test block than for the
    # frustration test block?). It has no threshold, so it is not affected by the known bias of
    # thresholded accuracy with only 4 training blocks (block accuracy is reported for reference).
    summ = []
    for name, g in sc.groupby("features", sort=False):
        diff = g["flow_paired"] - g["ctrl_paired"]
        summ.append({"features": name, "flow_vs_frustration_paired": g.flow_paired.mean(),
                     "control_paired": g.ctrl_paired.mean(), "difference": diff.mean(),
                     "p_difference": wilcoxon(diff, alternative="greater").pvalue,
                     "p_flow_vs_chance": wilcoxon(g.flow_paired - 0.5, alternative="greater").pvalue,
                     "p_control_vs_chance": wilcoxon(g.ctrl_paired - 0.5, alternative="greater").pvalue,
                     "n_people_flow_higher": int((diff > 0).sum()), "n_people_control_higher": int((diff < 0).sum()),
                     "flow_block_acc": g.flow_acc.mean(), "control_block_acc": g.ctrl_acc.mean()})
    summ = pd.DataFrame(summ)
    summ.to_csv(out / f"within_person_summary{tag}.csv", index=False)
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
