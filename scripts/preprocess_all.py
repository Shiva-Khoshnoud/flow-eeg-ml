"""Preprocess every subject in the segment table and save clean recordings.

Run from the project folder:
    python scripts/preprocess_all.py              # all subjects
    python scripts/preprocess_all.py 1 2 16       # only these subjects

Output (in data/processed):
    sub-01_clean_raw.fif ...  one cleaned 25-min recording per subject
    preprocess_qc.csv         one row per subject: bad channels, ICA components removed, errors
Subjects already done are skipped, so the script can be stopped and restarted.
"""
import sys
import time
import traceback

import mne
import pandas as pd

from flowml.config import PROJECT_ROOT, load_config
from flowml.preprocess import preprocess_subject
from flowml.segments import load_segments


def main(only=None):
    mne.set_log_level("ERROR")
    cfg = load_config()
    out_dir = PROJECT_ROOT / cfg["data"]["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    qc_file = out_dir / "preprocess_qc.csv"
    qc = pd.read_csv(qc_file).to_dict("records") if qc_file.exists() else []

    subjects = sorted(load_segments(cfg, with_eeg_only=True)["subject"].unique())
    if only:
        subjects = [s for s in subjects if s in only]

    for subject in subjects:
        out = out_dir / f"sub-{subject:02d}_clean_raw.fif"
        if out.exists():
            print(f"subject {subject:2d}: already done, skipping")
            continue
        t = time.time()
        try:
            clean, row = preprocess_subject(subject, cfg)
            clean.save(out, overwrite=True)
            row["status"] = "ok"
        except Exception as e:                       # keep going; record the problem
            row = {"subject": subject, "status": f"error: {e}"}
            traceback.print_exc()
        row["seconds"] = round(time.time() - t)
        qc = [r for r in qc if r["subject"] != subject] + [row]
        pd.DataFrame(qc).sort_values("subject").to_csv(qc_file, index=False)
        print(f"subject {subject:2d}: {row['status']}  bad={row.get('bad_channels', '')}  "
              f"ica removed={row.get('n_ica_removed', '')}  ({row['seconds']} s)")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or None)
