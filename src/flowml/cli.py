"""flowml command-line tool: per-person flow detector from recordings (2026-11-03).

    flowml features  --eeg clean_raw.fif --physio recording.vhdr --start-s 300 --end-s 540 --state flow --out flow.csv
    flowml calibrate --person sub-41 --windows flow.csv frustration.csv
    flowml detect    --person sub-41 --windows later.csv --out detected.csv
    flowml info      --person sub-41

features   cleaned EEG (MNE-readable, e.g. the .fif files of scripts/preprocess_all.py) and the raw
           recording with ECG and breathing channels (e.g. BrainVision .vhdr) -> one row per 10-s window
           (src/flowml/detector.py extract_features). Both files share the recording's time origin, so
           --start-s/--end-s cut the same span from both. Adds t_start_s (recording time), block (60-s
           chunk within the span, used by the calibration quality check) and, with --state, state.
calibrate  window tables with a state column (flow / frustration; at least 2 min each) -> detector,
           registered in the MLflow model registry as flow-detector-<person> (tag source = cli).
detect     window table -> p_flow, p_flow_smooth (last 60 s) and label per window, in time order.
info       registered versions of a person's detector with their calibration information.

Expected input problems print one line and exit with code 2. Tables: .csv, or .parquet by extension.
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from flowml.config import PROJECT_ROOT, load_config

BLOCK_S = 60            # calibration blocks: consecutive 60-s chunks of each span


class InputError(Exception):
    """A problem with the user's input: reported in one line, exit code 2."""


# ---------------------------------------------------------------- tables
def read_table(path):
    path = Path(path)
    if not path.exists():
        raise InputError(f"file not found: {path}")
    return pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)


def write_table(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False) if path.suffix.lower() == ".parquet" else df.to_csv(path, index=False)


# ---------------------------------------------------------------- features
def _read_recording(path):
    import mne
    path = Path(path)
    if not path.exists():
        raise InputError(f"file not found: {path}")
    return mne.io.read_raw(path, preload=False, verbose="error")


def _span(raw, start_s, end_s, what):
    dur = raw.n_times / raw.info["sfreq"]
    end_s = dur if end_s is None else end_s
    if not 0 <= start_s < end_s <= dur + 1e-9:
        raise InputError(f"span {start_s}-{end_s} s is outside the {what} recording (0-{dur:.1f} s)")
    i0, i1 = int(round(start_s * raw.info["sfreq"])), int(round(end_s * raw.info["sfreq"]))
    return i0, i1, end_s


def cmd_features(args):
    from flowml.detector import STATES, extract_features
    if args.state is not None and args.state not in STATES:
        raise InputError(f"--state must be one of {STATES}")
    eeg_raw = _read_recording(args.eeg).pick("eeg")
    phys_raw = _read_recording(args.physio)
    missing = [c for c in (args.ecg_channel, args.rsp_channel) if c not in phys_raw.ch_names]
    if missing:
        raise InputError(f"channels {missing} not in {args.physio} (use --ecg-channel / --rsp-channel)")
    e0, e1, end_s = _span(eeg_raw, args.start_s, args.end_s, "EEG")
    p0, p1, _ = _span(phys_raw, args.start_s, end_s, "physiology")
    eeg = eeg_raw.get_data(start=e0, stop=e1)
    ecg = phys_raw.get_data(picks=args.ecg_channel, start=p0, stop=p1)[0]
    rsp = phys_raw.get_data(picks=args.rsp_channel, start=p0, stop=p1)[0]
    try:
        f = extract_features(eeg, eeg_raw.ch_names, eeg_raw.info["sfreq"], ecg, rsp, phys_raw.info["sfreq"])
    except ValueError as e:
        raise InputError(str(e)) from None
    block = (f["t_start_s"] // BLOCK_S).astype(int)
    f["t_start_s"] = f["t_start_s"] + args.start_s
    f.insert(1, "block", block)
    if args.state:
        f.insert(1, "state", args.state)
    write_table(f, args.out)
    print(f"{len(f)} windows of 10 s ({args.start_s:g}-{end_s:g} s{', ' + args.state if args.state else ''}) "
          f"-> {args.out}")
    return 0


# ---------------------------------------------------------------- calibrate
def cmd_calibrate(args):
    from flowml.detector import CalibrationError, calibrate, model_name, save_detector
    from flowml.tracking import track_run
    tables = []
    for i, p in enumerate(args.windows):
        t = read_table(p)
        if "block" in t.columns:      # blocks of different files are different recording spans
            t = t.assign(block=t["block"].astype(str) + f"@{i}")
        tables.append(t)
    w = pd.concat(tables, ignore_index=True)
    if "t_start_s" in w.columns:
        w = w.sort_values(["state", "t_start_s"], kind="stable", ignore_index=True)
    try:
        det = calibrate(w, args.person)
    except CalibrationError as e:
        raise InputError(f"calibration failed: {e}") from None
    print(f"person {det.person}: {det.n_windows.get('flow', 0)} flow and "
          f"{det.n_windows.get('frustration', 0)} frustration windows")
    if det.quality:
        q = det.quality
        print(f"quality check ({q['cv_folds']} folds, leave one block per state out): "
              f"paired accuracy {q['cv_paired_acc']:.2f}, window AUC {q['cv_window_auc']:.2f} "
              f"(not a guarantee for later data)")
    else:
        print("quality check skipped (needs a block column with at least 2 blocks per state)")
    for msg in det.warnings:
        print(f"warning: {msg}")
    if args.no_register:
        print("not registered (--no-register)")
        return 0
    with track_run("flow-detector", det.person, {"source": "cli", "windows": ", ".join(map(str, args.windows))},
                   root=args.root) as run:
        info = save_detector(det, run, tags={"source": "cli"})
    print(f"registered as {model_name(det.person)} version {info.registered_model_version}")
    return 0


# ---------------------------------------------------------------- detect
def cmd_detect(args):
    from flowml.detector import FEATURES, detect
    w = read_table(args.windows)
    missing = [c for c in FEATURES if c not in w.columns]
    if missing:
        raise InputError(f"{args.windows} lacks {len(missing)} feature columns, e.g. {', '.join(missing[:3])}")
    if "t_start_s" in w.columns:
        w = w.sort_values("t_start_s", kind="stable", ignore_index=True)
    det = _load(args.person, args.version, args.root)
    out = detect(det, w)
    write_table(out, args.out)
    share = (out["label"] == "flow").mean()
    print(f"{len(out)} windows -> {args.out}; labelled flow: {share:.0%} (smoothed p_flow > 0.5)")
    return 0


def _load(person, version, root):
    from mlflow.exceptions import MlflowException
    from flowml.detector import load_detector
    try:
        return load_detector(person, version=version, root=root)
    except (LookupError, MlflowException) as e:
        raise InputError(f"no detector for {person} (version {version}) in {root}: {str(e).splitlines()[0]}") from None


# ---------------------------------------------------------------- info
def cmd_info(args):
    from mlflow import MlflowClient
    from flowml.detector import model_name
    from flowml.tracking import tracking_uri
    client = MlflowClient(tracking_uri(args.root))
    name = model_name(args.person)
    versions = sorted(client.search_model_versions(f"name='{name}'"), key=lambda v: int(v.version))
    if not versions:
        raise InputError(f"no detector registered as {name} in {args.root}")
    print(f"{name}: {len(versions)} version(s)")
    for v in versions:
        run = client.get_run(v.run_id).data
        m, p = run.metrics, run.params
        created = pd.Timestamp(v.creation_timestamp, unit="ms").strftime("%Y-%m-%d %H:%M")
        tags = ", ".join(f"{k}={val}" for k, val in sorted(v.tags.items())) or "none"
        quality = (f"paired accuracy {m['cv_paired_acc']:.2f}, window AUC {m['cv_window_auc']:.2f}"
                   if "cv_paired_acc" in m else "none")
        print(f"  version {v.version}  {created}  windows flow {p.get('n_windows_flow', '?')} / frustration "
              f"{p.get('n_windows_frustration', '?')}  quality: {quality}  tags: {tags}")
        if "calibration_warnings" in run.tags:
            print(f"    warnings: {run.tags['calibration_warnings']}")
    return 0


# ---------------------------------------------------------------- parser
def build_parser():
    try:
        extra = load_config()["preprocess"]["extra_channels"]
    except (OSError, KeyError):
        extra = {"ECG": "ecg", "RP": "misc"}
    ecg_default = next((ch for ch, t in extra.items() if t == "ecg"), "ECG")
    rsp_default = next((ch for ch, t in extra.items() if t == "misc"), "RP")
    ap = argparse.ArgumentParser(prog="flowml", description="Per-person flow vs frustration detector "
                                 "(10-s windows of EEG, heart and breathing features).")
    sub = ap.add_subparsers(dest="command", required=True)

    f = sub.add_parser("features", help="recordings -> 10-s window features")
    f.add_argument("--eeg", required=True, help="cleaned EEG recording (e.g. sub-XX_clean_raw.fif)")
    f.add_argument("--physio", required=True, help="recording with ECG and breathing channels (e.g. .vhdr)")
    f.add_argument("--start-s", type=float, default=0.0, help="span start in recording seconds (default 0)")
    f.add_argument("--end-s", type=float, default=None, help="span end in recording seconds (default: end)")
    f.add_argument("--state", help="label the windows: flow or frustration (for calibration)")
    f.add_argument("--ecg-channel", default=ecg_default, help=f"ECG channel name (default {ecg_default})")
    f.add_argument("--rsp-channel", default=rsp_default, help=f"breathing channel name (default {rsp_default})")
    f.add_argument("--out", required=True, help="output table (.csv or .parquet)")
    f.set_defaults(func=cmd_features)

    c = sub.add_parser("calibrate", help="labelled window tables -> registered detector")
    c.add_argument("--person", required=True, help="person id, e.g. sub-41")
    c.add_argument("--windows", required=True, nargs="+", help="window tables with a state column")
    c.add_argument("--no-register", action="store_true", help="only check; do not register the detector")
    c.set_defaults(func=cmd_calibrate)

    d = sub.add_parser("detect", help="window table -> flow probability and label per window")
    d.add_argument("--person", required=True)
    d.add_argument("--windows", required=True, help="window table (time order from t_start_s if present)")
    d.add_argument("--version", default="latest", help="registered version (default latest)")
    d.add_argument("--out", required=True, help="output table (.csv or .parquet)")
    d.set_defaults(func=cmd_detect)

    i = sub.add_parser("info", help="registered versions of a person's detector")
    i.add_argument("--person", required=True)
    i.set_defaults(func=cmd_info)

    for p in (c, d, i):
        p.add_argument("--root", type=Path, default=PROJECT_ROOT,
                       help="folder with the MLflow registry (mlflow.db, mlruns/); default: the project")
    return ap


def main(argv=None):
    # keep MLflow's progress bars and assistant hints out of the tool's output
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except InputError as e:
        print(f"flowml {args.command}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
