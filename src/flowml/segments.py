"""Read the segment table: when each state (boredom, flow, frustration) happened in each session."""
import pandas as pd

from flowml.config import PROJECT_ROOT

# state name -> column prefix in IntervalOnsets.xlsx (e.g. FlStart, FlStop)
STATE_COLUMNS = {"boredom": "Bor", "flow": "Fl", "frustration": "Frs"}


class DataError(ValueError):
    """Raised when the data breaks one of our rules."""


def wide_to_long(wide, exclude_subjects):
    """One row per participant -> one row per segment (3 per participant)."""
    wide = wide[~wide["Subject"].isin(exclude_subjects)]
    rows = []
    for _, r in wide.iterrows():
        for state, prefix in STATE_COLUMNS.items():
            rows.append({
                "subject": int(r["Subject"]),
                "group": r["Gamers"],
                "state": state,
                "start_min": r[f"{prefix}Start"],
                "end_min": r[f"{prefix}Stop"],
            })
    return pd.DataFrame(rows)


def validate_segments(seg, session_minutes, segment_minutes):
    """Stop with a clear message if any participant's segments break a rule."""
    for subject, g in seg.groupby("subject"):
        if sorted(g["state"]) != sorted(STATE_COLUMNS):
            raise DataError(f"subject {subject}: needs each state exactly once, got {list(g['state'])}")
        if ((g["end_min"] - g["start_min"]) != segment_minutes).any():
            raise DataError(f"subject {subject}: every segment must last {segment_minutes} min")
        if (g["start_min"] < 0).any() or (g["end_min"] > session_minutes).any():
            raise DataError(f"subject {subject}: segment outside 0-{session_minutes} min")
        g = g.sort_values("start_min")
        if (g["start_min"].iloc[1:].to_numpy() < g["end_min"].iloc[:-1].to_numpy()).any():
            raise DataError(f"subject {subject}: segments overlap")


def load_segments(cfg, with_eeg_only=False):
    """Read the Excel file named in the config, reshape it, check it, return it.

    with_eeg_only=True also drops subjects listed under data.missing_eeg (no EEG yet)."""
    d = cfg["data"]
    wide = pd.read_excel(PROJECT_ROOT / d["segments_file"])
    exclude = list(d["exclude_subjects"])
    if with_eeg_only:
        exclude += list(d.get("missing_eeg", []))
    seg = wide_to_long(wide, exclude)
    validate_segments(seg, d["session_minutes"], d["segment_minutes"])
    return seg


def cut_segments(raw, seg_subject):
    """Cut one subject's clean 25-min recording into its three 4-min state segments.

    seg_subject: the rows of the segment table for this subject.
    Returns {state: Raw}. Times are minutes from the start of the recording.
    """
    out = {}
    for _, r in seg_subject.iterrows():
        tmin, tmax = r["start_min"] * 60, r["end_min"] * 60
        if tmax > raw.times[-1] + 1 / raw.info["sfreq"]:
            raise DataError(f"subject {r['subject']}: {r['state']} ends at {r['end_min']} min, "
                            f"recording ends at {raw.times[-1] / 60:.2f} min")
        out[r["state"]] = raw.copy().crop(tmin, tmax, include_tmax=False)
    return out
