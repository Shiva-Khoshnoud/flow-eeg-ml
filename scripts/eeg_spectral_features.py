"""EEG frequency + complexity features per window for every participant (src/flowml/spectral.py).
Default: 120-s windows of the flow and frustration segments.
Output: data/processed/eeg_spectral_<window>s.parquet

    python scripts/eeg_spectral_features.py                 # 120-s windows
    python scripts/eeg_spectral_features.py --window-s 30
"""
import argparse
import time
import warnings

import mne
import pandas as pd

from flowml.config import PROJECT_ROOT, load_config
from flowml.segments import cut_segments, load_segments
from flowml.spectral import window_features

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-s", type=int, default=120)
    ap.add_argument("--states", nargs="+", default=["flow", "frustration"])
    args = ap.parse_args()
    cfg = load_config()
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    seg = load_segments(cfg, with_eeg_only=True)
    seg = seg[seg["state"].isin(args.states)]
    rows = []
    for s in sorted(seg["subject"].unique()):
        t = time.time()
        raw = mne.io.read_raw_fif(out / f"sub-{s:02d}_clean_raw.fif", preload=True, verbose="error").pick("eeg")
        for state, r in cut_segments(raw, seg[seg["subject"] == s]).items():
            X, sf = r.get_data(), r.info["sfreq"]
            n = int(args.window_s * sf)
            for w in range(X.shape[1] // n):
                rows.append({"subject": s, "state": state, "window": w,
                             **window_features(X[:, w * n:(w + 1) * n], r.ch_names, sf)})
        print(f"sub-{s:02d} done ({time.time() - t:.0f} s)", flush=True)
    pd.DataFrame(rows).to_parquet(out / f"eeg_spectral_{args.window_s}s.parquet", index=False)


if __name__ == "__main__":
    main()
