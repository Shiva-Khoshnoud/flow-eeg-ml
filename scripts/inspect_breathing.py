"""Scroll through one participant's whole breathing signal with the detected breaths (2026-11-15).

    python scripts/inspect_breathing.py --subject 10

Opens MNE's signal browser (a separate window). Navigate: left/right arrow = scroll in time,
Home/End = show less/more time, +/- = amplitude, up/down = channels, close the window to quit.

Channels (25-min session, shown at 100 Hz):
  RP raw       breathing belt as recorded
  RP clean     neurokit2's cleaned signal, on which breaths are detected
  breath rate  neurokit2's rate in breaths per minute (the rsp_rate feature is its mean per 10-s window)
  ECG          to see whether heartbeats leak into the breathing signal
Markers: the boredom / flow / frustration segments; 'breath' at every breath detected exactly as in the
study (neurokit2 on each 4-min segment separately); 'rate>40' over the 10-s study windows whose rsp_rate
was above 40 per minute. Outside the segments, RP clean and breath rate come from processing the whole
session (no breath markers there; those parts were not used in the study).

Shows the data on this computer only; nothing is saved.
"""
import argparse

import mne
import neurokit2 as nk
import numpy as np
import pandas as pd

from flowml.config import PROJECT_ROOT, load_config
from flowml.preprocess import crop_session, find_vhdr
from flowml.segments import load_segments
from flowml.within_person import BLOCKS, WIN_S

LIMIT = 40          # breaths per minute (monitoring threshold under discussion)
SHOW_HZ = 100


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", type=int, required=True, help="participant number, e.g. 10")
    ap.add_argument("--window-s", type=float, default=60, help="seconds shown at once (default 60)")
    args = ap.parse_args()
    cfg = load_config()
    d = cfg["data"]
    seg = load_segments(cfg)
    seg = seg[seg.subject == args.subject]
    if seg.empty:
        ap.error(f"no segments for subject {args.subject} in IntervalOnsets.xlsx")

    raw = mne.io.read_raw_brainvision(find_vhdr(PROJECT_ROOT / d["raw_dir"], args.subject), preload=False,
                                      verbose="error")
    raw.pick(["ECG", "RP"]).load_data(verbose="error")
    raw = crop_session(raw, d["session_minutes"])
    sf = raw.info["sfreq"]
    rp = raw.get_data(picks="RP")[0]
    ecg = raw.get_data(picks="ECG")[0]

    # whole session first (fills the parts outside the segments), then each segment exactly as in the study
    whole, _ = nk.rsp_process(rp, sampling_rate=sf)
    clean, rate = whole["RSP_Clean"].to_numpy().copy(), whole["RSP_Rate"].to_numpy().copy()
    onsets, durations, labels = [], [], []
    try:
        study = pd.read_parquet(PROJECT_ROOT / d["processed_dir"] / "within_person_windows.parquet")
        study = study[study.subject == args.subject]
    except (OSError, KeyError):
        study = None

    print(f"sub-{args.subject:02d}: breathing per segment (study processing)")
    for _, r in seg.sort_values("start_min").iterrows():
        a, b = int(r.start_min * 60 * sf), int(r.end_min * 60 * sf)
        sig, info = nk.rsp_process(rp[a:b], sampling_rate=sf)
        clean[a:b], rate[a:b] = sig["RSP_Clean"].to_numpy(), sig["RSP_Rate"].to_numpy()
        onsets.append(r.start_min * 60); durations.append((r.end_min - r.start_min) * 60); labels.append(r.state)
        peaks = np.asarray(info["RSP_Peaks"])
        onsets += list(r.start_min * 60 + peaks / sf); durations += [0.0] * len(peaks); labels += ["breath"] * len(peaks)
        win_rates = []
        for k, (b0, b1) in enumerate(BLOCKS):
            for w in range(int((b1 - b0) // WIN_S)):
                t0 = b0 + w * WIN_S
                v = float(np.nanmean(sig["RSP_Rate"].to_numpy()[int(t0 * sf):int((t0 + WIN_S) * sf)]))
                win_rates.append(v)
                if v > LIMIT:
                    onsets.append(r.start_min * 60 + t0); durations.append(WIN_S); labels.append(f"rate>{LIMIT}")
        win_rates = np.array(win_rates)
        line = (f"  {r.state:12s} {r.start_min:g}-{r.end_min:g} min: {len(peaks)} breaths "
                f"({len(peaks) / ((r.end_min - r.start_min)):.1f}/min), median window rate {np.median(win_rates):.1f}, "
                f"windows above {LIMIT}/min: {(win_rates > LIMIT).sum()} of {len(win_rates)}")
        if study is not None and r.state in set(study["period"]):
            ref = study[study.period == r.state].sort_values(["block", "window"])["rsp_rate"].to_numpy()
            line += f"  [study table: {(ref > LIMIT).sum()}; max difference {np.nanmax(np.abs(ref - win_rates)):.2g}]"
        print(line)

    info = mne.create_info(["RP raw", "RP clean", "breath rate", "ECG"], sf, ["resp", "bio", "misc", "ecg"])
    view = mne.io.RawArray(np.vstack([rp, clean, rate, ecg]), info, verbose="error")
    view.set_annotations(mne.Annotations(onsets, durations, labels))
    view.resample(SHOW_HZ, verbose="error")
    print("opening the viewer: arrows = scroll, Home/End = time span, +/- = amplitude; close it to quit")
    view.plot(duration=args.window_s, scalings="auto", title=f"sub-{args.subject:02d} breathing",
              show_scrollbars=True, block=True, verbose="error")


if __name__ == "__main__":
    main()
