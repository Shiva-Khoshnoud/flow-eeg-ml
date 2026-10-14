"""Save the full-session ECG and respiration (RP) signals of every participant as a small file
(data/processed/physio_full/sub-XX.npz, 1000 Hz, session cropped like the EEG), so later
analyses don't need the large raw recordings.

    python scripts/physio_full_signals.py
"""
import warnings

import mne
import numpy as np

from flowml.config import PROJECT_ROOT, load_config
from flowml.preprocess import crop_session, find_vhdr
from flowml.segments import load_segments

warnings.filterwarnings("ignore")


def main():
    cfg = load_config()
    out = PROJECT_ROOT / cfg["data"]["processed_dir"] / "physio_full"
    out.mkdir(exist_ok=True)
    for s in sorted(load_segments(cfg, with_eeg_only=True)["subject"].unique()):
        raw = mne.io.read_raw_brainvision(find_vhdr(PROJECT_ROOT / cfg["data"]["raw_dir"], s), verbose="error")
        raw.pick(["ECG", "RP"]).load_data(verbose="error")
        raw = crop_session(raw, cfg["data"]["session_minutes"])
        np.savez_compressed(out / f"sub-{s:02d}.npz", ecg=raw.get_data(picks="ECG")[0].astype(np.float32),
                            rsp=raw.get_data(picks="RP")[0].astype(np.float32), sfreq=raw.info["sfreq"])
        print(f"sub-{s:02d} saved", flush=True)


if __name__ == "__main__":
    main()
