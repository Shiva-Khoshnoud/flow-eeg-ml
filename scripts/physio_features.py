"""Heart and respiration features per 30-s chunk for every participant (raw ECG + RP channels).
Output: data/processed/physio_features.parquet and physio_qc.csv (one row per participant).
Details of the features: src/flowml/physio.py.

    python scripts/physio_features.py                  # 30-s chunks  -> physio_features.parquet
    python scripts/physio_features.py --window-s 120   # 120-s windows -> physio_features_120s.parquet
                                                       #   (LF/HF computed on the window itself)
"""
import argparse
import time
import warnings

import pandas as pd

from flowml.config import PROJECT_ROOT, load_config
from flowml.physio import PHYSIO_FEATURES, subject_physio_features
from flowml.segments import load_segments

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-s", type=int, default=None, help="window length (default: features.chunk_s)")
    args = ap.parse_args()
    cfg = load_config()
    win = args.window_s or cfg["features"]["chunk_s"]
    tag = "" if win == cfg["features"]["chunk_s"] else f"_{win}s"
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    seg = load_segments(cfg, with_eeg_only=True)
    feats, qc = [], []
    for s in sorted(seg["subject"].unique()):
        t = time.time()
        try:
            f = subject_physio_features(s, seg, cfg, window_s=win)
        except Exception as e:                      # keep going; report the participant
            print(f"sub-{s:02d}: FAILED ({e})", flush=True)
            qc.append({"subject": s, "status": f"failed: {e}"})
            continue
        feats.append(f)
        qc.append({"subject": s, "status": "ok", "chunks": len(f),
                   "ecg_bad_pct_mean": f["ecg_bad_pct"].mean(), "ecg_bad_pct_max": f["ecg_bad_pct"].max(),
                   "chunks_with_missing": int(f[PHYSIO_FEATURES].isna().any(axis=1).sum()),
                   "hr_mean": f["hr_mean"].mean(), "rsp_rate_mean": f["rsp_rate"].mean()})
        print(f"sub-{s:02d}: {len(f)} chunks, HR {qc[-1]['hr_mean']:.0f} bpm, "
              f"resp {qc[-1]['rsp_rate_mean']:.1f}/min, rejected RR {qc[-1]['ecg_bad_pct_mean']:.1f}% "
              f"({time.time() - t:.0f} s)", flush=True)
    pd.concat(feats, ignore_index=True).to_parquet(out / f"physio_features{tag}.parquet", index=False)
    pd.DataFrame(qc).to_csv(out / f"physio_qc{tag}.csv", index=False)
    print(f"saved physio_features{tag}.parquet and physio_qc{tag}.csv")


if __name__ == "__main__":
    main()
