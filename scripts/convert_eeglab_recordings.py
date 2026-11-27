"""Combine EEGLAB EEG + ECG + breathing exports into one recording per participant (2026-11-26).

Participants 36, 43 and 44 have no BrainVision files, only the original study's exports (250 Hz):
  EEG        data/raw/P<id>/G_<id>_2.set (+ .fdt)
  ECG        <source>/ECGfiles/Initialmatfiles/G<id>2ECG.mat   (µV)
  breathing  <source>/RPfiles/wholeGaming/G<id>2RP.mat          (mV)
The two .mat files are copied into data/raw/P<id>/ (git-ignored) and the three signals are written as
data/raw/P<id>/G_<id>_2_combined_raw.fif (BrainVision channel names, volts), which
flowml.preprocess.find_recording picks up when there is no .vhdr.

--validate: the same conversion for participants that also have BrainVision files (default 1-5), from the
source folder's exports, into data/processed/eeglab_validation/raw/P<id>/ (to compare both routes).

    python scripts/convert_eeglab_recordings.py
    python scripts/convert_eeglab_recordings.py --validate
"""
import argparse
import shutil
from pathlib import Path

from flowml.config import PROJECT_ROOT, load_config
from flowml.eeglab_io import read_eeglab_with_physio

SOURCE = Path(r"D:\EUProjectIGPP\FlowcorrelatesStudy")


def physio_files(source, sid):
    return (source / "ECGfiles" / "Initialmatfiles" / f"G{sid:02d}2ECG.mat",
            source / "RPfiles" / "wholeGaming" / f"G{sid:02d}2RP.mat")


def convert(set_path, ecg_mat, rp_mat, out_path):
    raw = read_eeglab_with_physio(set_path, ecg_mat, rp_mat)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw.save(out_path, overwrite=True, verbose="error")
    print(f"{out_path.relative_to(PROJECT_ROOT)}: {len(raw.ch_names)} channels, {raw.info['sfreq']:.0f} Hz, "
          f"{raw.times[-1] / 60:.2f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=SOURCE, help="folder of the original study's exports")
    ap.add_argument("--subjects", type=int, nargs="*", help="default: 36 43 44 (with --validate: 1-5)")
    ap.add_argument("--validate", action="store_true", help="convert participants that also have BrainVision files")
    args = ap.parse_args()
    raw_dir = PROJECT_ROOT / load_config()["data"]["raw_dir"]

    if args.validate:
        out_dir = PROJECT_ROOT / "data" / "processed" / "eeglab_validation" / "raw"
        for sid in args.subjects or [1, 2, 3, 4, 5]:
            ecg, rp = physio_files(args.source, sid)
            set_path = args.source / "Microstateanalysis" / "SetfilesEEG" / f"G_{sid:02d}_2.set"
            convert(set_path, ecg, rp, out_dir / f"P{sid:02d}" / f"G_{sid:02d}_2_combined_raw.fif")
        return

    for sid in args.subjects or [36, 43, 44]:
        folder = raw_dir / f"P{sid:02d}"
        local = []
        for src in physio_files(args.source, sid):
            dst = folder / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
            local.append(dst)
        convert(folder / f"G_{sid:02d}_2.set", *local, folder / f"G_{sid:02d}_2_combined_raw.fif")


if __name__ == "__main__":
    main()
