"""flowml command-line tool: per-person flow detector from recordings (2026-11-03).

    flowml run --raw recording.vhdr --person sub-41 --flow 360 600 --frustration 840 1080 --out-dir results/sub-41

run        the whole workflow in one command: cleans the EEG of the whole recording, takes the flow
           and frustration periods (first 240 s of each; three 60-s blocks with 30-s gaps, as in the
           study), calibrates on blocks 1-2 of each period, detects on the held-out block 3 and reports
           the result; registers the tested detector. Only the two labelled periods are used.

The single steps, for other uses:

    flowml preprocess --raw recording.vhdr --out sub-41_clean_raw.fif
    flowml features  --eeg clean_raw.fif --physio recording.vhdr --start-s 300 --end-s 540 --state flow --out flow.csv
    flowml calibrate --person sub-41 --windows flow.csv frustration.csv
    flowml detect    --person sub-41 --windows later.csv --out detected.csv
    flowml info      --person sub-41

preprocess raw recording -> cleaned, average-referenced EEG (src/flowml/preprocess.py, the study's
           steps and settings: 1-40 Hz, 250 Hz, bad channels, ASR, ICA + ICLabel, interpolation).
           ICA is fitted on the whole recording, so this is for recorded sessions, not live use.
features   cleaned EEG (MNE-readable, e.g. the .fif files of flowml preprocess) and the raw
           recording with ECG and breathing channels (e.g. BrainVision .vhdr) -> one row per 10-s window
           (src/flowml/detector.py extract_features). Both files share the recording's time origin, so
           --start-s/--end-s cut the same span from both. Adds t_start_s (recording time), block (60-s
           chunk within the span, used by the calibration quality check) and, with --state, state.
calibrate  window tables with a state column (flow / frustration; at least 2 min each) -> detector,
           registered in the MLflow model registry as flow-detector-<person> (tag source = cli).
detect     window table -> p_flow, p_flow_smooth (last 60 s) and label per window, in time order.
info       registered versions of a person's detector with their calibration information.
to-json    window table -> request body for the web service (src/flowml/service.py), e.g. to paste
           into http://127.0.0.1:8000/docs:
           flowml to-json --windows windows.csv --for detect --role test --state flow --out detect_flow.json

Expected input problems print one line and exit with code 2. Tables: .csv, or .parquet by extension.
"""
import argparse
import os
import sys
import warnings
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


# ---------------------------------------------------------------- preprocess
def cmd_preprocess(args):
    out = Path(args.out)
    if not out.name.endswith(("_raw.fif", "-raw.fif")):
        raise InputError("--out must end in _raw.fif (MNE naming), e.g. sub-41_clean_raw.fif")
    qc = _clean(args, out)
    if args.qc:
        write_table(pd.DataFrame([qc]), args.qc)
        print(f"quality report -> {args.qc}")
    return 0


def _clean(args, out):
    """Clean args.raw with the study's steps and save it to out; returns the quality report."""
    import time
    from flowml.preprocess import PreprocessError, preprocess_recording
    src = Path(args.raw)
    if not src.exists():
        raise InputError(f"file not found: {src}")
    pp = dict(load_config()["preprocess"])
    pp["extra_channels"] = {args.ecg_channel: "ecg", args.rsp_channel: "misc"}
    if args.online_reference is not None:
        pp["online_reference"] = None if args.online_reference.lower() == "none" else args.online_reference
    t = time.time()
    print(f"cleaning {src.name} (filter, bad channels, ASR, ICA + ICLabel); this takes a minute or two ...",
          flush=True)
    try:
        with warnings.catch_warnings():
            # known MNE notices for these steps (documented in the README), kept off the screen
            for msg in ("The unit for channel", "Location for this channel is unknown",
                        "Montage name 'standard_1020' is deprecated", "The provided Raw instance is not filtered"):
                warnings.filterwarnings("ignore", message=msg)
            clean, qc = preprocess_recording(src, pp, session_minutes=args.crop_minutes)
    except (PreprocessError, ValueError) as e:    # ValueError: e.g. channel names not in the montage
        raise InputError(f"preprocessing failed: {str(e).splitlines()[0]}") from None
    out.parent.mkdir(parents=True, exist_ok=True)
    clean.save(out, overwrite=True, verbose="error")
    qc["seconds"] = round(time.time() - t)
    print(f"{qc['minutes']:.1f} min cleaned in {qc['seconds']} s -> {out}")
    print(f"bad channels (interpolated): {qc['bad_channels'] or 'none'}")
    print(f"ICA components removed: {qc['n_ica_removed']} of {qc['n_ica']} ({qc['ica_removed'] or 'none'})")
    return qc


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


def _open_recordings(eeg_path, physio_path, ecg_channel, rsp_channel):
    eeg_raw = _read_recording(eeg_path).pick("eeg")
    phys_raw = _read_recording(physio_path)
    missing = [c for c in (ecg_channel, rsp_channel) if c not in phys_raw.ch_names]
    if missing:
        raise InputError(f"channels {missing} not in {physio_path} (use --ecg-channel / --rsp-channel)")
    return eeg_raw, phys_raw


def _span_features(eeg_raw, phys_raw, start_s, end_s, ecg_channel, rsp_channel, blocks=None):
    """Features of one span (recording seconds); t_start_s stays relative to the span start."""
    from flowml.detector import extract_features
    e0, e1, end_s = _span(eeg_raw, start_s, end_s, "EEG")
    p0, p1, _ = _span(phys_raw, start_s, end_s, "physiology")
    eeg = eeg_raw.get_data(start=e0, stop=e1)
    ecg = phys_raw.get_data(picks=ecg_channel, start=p0, stop=p1)[0]
    rsp = phys_raw.get_data(picks=rsp_channel, start=p0, stop=p1)[0]
    try:
        f = extract_features(eeg, eeg_raw.ch_names, eeg_raw.info["sfreq"], ecg, rsp, phys_raw.info["sfreq"],
                             blocks=blocks)
    except ValueError as e:
        raise InputError(str(e)) from None
    return f, end_s


def cmd_features(args):
    from flowml.detector import STATES
    if args.state is not None and args.state not in STATES:
        raise InputError(f"--state must be one of {STATES}")
    eeg_raw, phys_raw = _open_recordings(args.eeg, args.physio, args.ecg_channel, args.rsp_channel)
    f, end_s = _span_features(eeg_raw, phys_raw, args.start_s, args.end_s, args.ecg_channel, args.rsp_channel)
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
    _print_flags(out, w)
    return 0


def _print_flags(result, windows, indent=""):
    """One line on the monitoring flags (flowml.monitoring); returns the counts."""
    from flowml.monitoring import flag_summary, missing_quality_columns
    s = flag_summary(result)
    print(f"{indent}flagged: {s['flagged']} of {s['windows']} windows (outside the calibration range "
          f"{s['out_of_calibration_range']}, signal problems {s['signal_problems']}); see columns "
          "out_of_range and signal_flags")
    skipped = missing_quality_columns(windows)
    if skipped:
        print(f"{indent}note: no {', '.join(skipped)} column in the table, so those checks were skipped")
    return s


# ---------------------------------------------------------------- run (the whole workflow)
SEGMENT_BLOCKS = [(0, 60), (90, 150), (180, 240)]   # study design: three 60-s blocks, 30-s gaps
CAL_BLOCKS, TEST_BLOCK = (0, 1), 2                  # as in the demo: calibrate on 2 + 2, test on 1 + 1
SEGMENT_S = SEGMENT_BLOCKS[-1][1]


def cmd_run(args):
    """Raw recording + flow and frustration periods -> cleaned EEG, features of the two periods,
    detector calibrated on the first two blocks of each period, tested on the third (held out)."""
    import json
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from flowml.detector import CalibrationError, calibrate, detect, model_name, save_detector
    from flowml.tracking import track_run
    periods = {"flow": args.flow, "frustration": args.frustration}
    # check the periods before the slow cleaning step
    dur = _read_recording(args.raw).times[-1]
    if args.crop_minutes:
        dur = min(dur, args.crop_minutes * 60)
    for st, (a, b) in periods.items():
        if not 0 <= a < b <= dur + 1e-9:
            raise InputError(f"--{st} {a:g} {b:g} is outside the recording (0-{dur:.0f} s)")
        if b - a < SEGMENT_S:
            raise InputError(f"--{st} {a:g} {b:g} is {b - a:g} s; at least {SEGMENT_S} s (4 min) are needed "
                             "for three 60-s blocks with 30-s gaps")
    (fa, fb), (ra, rb) = args.flow, args.frustration
    if fa < rb and ra < fb:
        raise InputError("the flow and frustration periods overlap")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("1/4 cleaning the EEG of the whole recording")
    clean_path = out_dir / f"{args.person}_clean_raw.fif"
    qc = _clean(args, clean_path)

    print(f"2/4 features: 10-s windows in blocks {SEGMENT_BLOCKS} s of each period")
    eeg_raw, phys_raw = _open_recordings(clean_path, args.raw, args.ecg_channel, args.rsp_channel)
    tables = []
    for st, (a, b) in periods.items():
        if b - a > SEGMENT_S:
            print(f"    {st}: {b - a:g} s given; the first {SEGMENT_S} s ({a:g}-{a + SEGMENT_S:g} s) are used")
        f, _ = _span_features(eeg_raw, phys_raw, a, a + SEGMENT_S, args.ecg_channel, args.rsp_channel,
                              blocks=SEGMENT_BLOCKS)
        f["t_start_s"] += a
        f.insert(1, "state", st)
        f.insert(3, "role", np.where(f["block"] == TEST_BLOCK, "test", "calibration"))
        tables.append(f)
    w = pd.concat(tables, ignore_index=True)
    write_table(w, out_dir / "windows.csv")

    print(f"3/4 calibrating on blocks {', '.join(str(b + 1) for b in CAL_BLOCKS)} of each period")
    try:
        det = calibrate(w[w["role"] == "calibration"], args.person)
    except CalibrationError as e:
        raise InputError(f"calibration failed: {e}") from None
    q = det.quality
    print(f"    {det.n_windows['flow']} flow and {det.n_windows['frustration']} frustration windows; "
          f"quality check ({q['cv_folds']} folds): paired accuracy {q['cv_paired_acc']:.2f}, "
          f"window AUC {q['cv_window_auc']:.2f}")
    for msg in det.warnings:
        print(f"    warning: {msg}")

    print(f"4/4 detecting on block {TEST_BLOCK + 1} of each period (held out, not used for calibration)")
    res = {st: detect(det, w[(w["state"] == st) & (w["role"] == "test")].sort_values("t_start_s"))
           for st in periods}
    p_f, p_r = res["flow"]["p_flow"].to_numpy(), res["frustration"]["p_flow"].to_numpy()
    truth = np.r_[np.ones(len(p_f)), np.zeros(len(p_r))]
    held = {"paired_acc": 1.0 if p_f.mean() > p_r.mean() else 0.5 if p_f.mean() == p_r.mean() else 0.0,
            "window_auc": float(roc_auc_score(truth, np.r_[p_f, p_r])),
            "label_acc_flow": float((res["flow"]["label"] == "flow").mean()),
            "label_acc_frustration": float((res["frustration"]["label"] == "frustration").mean())}
    held["label_acc_smooth"] = (held["label_acc_flow"] * len(p_f) + held["label_acc_frustration"] * len(p_r)) \
        / (len(p_f) + len(p_r))
    write_table(pd.concat(res.values(), ignore_index=True), out_dir / "detection.csv")
    print(f"    flow minute scored above frustration minute: {'yes' if held['paired_acc'] == 1 else 'no'} "
          f"(mean p_flow {p_f.mean():.2f} vs {p_r.mean():.2f}); window AUC {held['window_auc']:.2f}; "
          f"correct labels: flow {held['label_acc_flow']:.0%}, frustration {held['label_acc_frustration']:.0%}")
    print("    (one held-out minute per state: a single comparison, not a significance test)")
    flags = _print_flags(pd.concat(res.values()), w, indent="    ")

    version = None
    if not args.no_register:
        params = {"source": "cli run", "raw": str(args.raw), "flow_s": f"{fa:g}-{fa + SEGMENT_S:g}",
                  "frustration_s": f"{ra:g}-{ra + SEGMENT_S:g}",
                  "calibration_blocks": ", ".join(map(str, CAL_BLOCKS)), "test_block": TEST_BLOCK}
        with track_run("flow-detector", det.person, params, root=args.root) as run:
            info = save_detector(det, run, {f"heldout_{k}": v for k, v in held.items()}, tags={"source": "cli"})
        version = int(info.registered_model_version)
        print(f"registered as {model_name(det.person)} version {version} (the model tested above)")
    else:
        print("not registered (--no-register)")

    summary = {"person": det.person, "raw": str(args.raw), "clean_eeg": str(clean_path),
               "flow_s": [fa, fa + SEGMENT_S], "frustration_s": [ra, ra + SEGMENT_S],
               "blocks_s": SEGMENT_BLOCKS, "calibration_blocks": list(CAL_BLOCKS), "test_block": TEST_BLOCK,
               "preprocess": qc, "n_windows": det.n_windows, "quality_check": q, "warnings": det.warnings,
               "heldout": held, "heldout_flags": flags, "registered_version": version}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"results -> {out_dir} (windows.csv, detection.csv, summary.json, cleaned EEG)")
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
    from flowml.detector import detector_versions, model_name
    name = model_name(args.person)
    versions = detector_versions(args.person, args.root)
    if not versions:
        raise InputError(f"no detector registered as {name} in {args.root}")
    print(f"{name}: {len(versions)} version(s)")
    for v in versions:
        tags = ", ".join(f"{k}={val}" for k, val in v["tags"].items()) or "none"
        q = v["quality"]
        quality = f"paired accuracy {q['cv_paired_acc']:.2f}, window AUC {q['cv_window_auc']:.2f}" if q else "none"
        nw = v["n_windows"]
        print(f"  version {v['version']}  {v['created']}  windows flow {nw.get('flow', '?')} / frustration "
              f"{nw.get('frustration', '?')}  quality: {quality}  tags: {tags}")
        if v["warnings"]:
            print(f"    warnings: {'; '.join(v['warnings'])}")
    return 0


# ---------------------------------------------------------------- to-json
def cmd_to_json(args):
    """Window table -> JSON request body for the web service ({"windows": [...]}, NaN as null)."""
    import json
    import numpy as np
    from flowml.detector import FEATURES
    from flowml.monitoring import QUALITY_COLUMNS
    from flowml.service import MAX_WINDOWS
    w = read_table(args.windows)
    for col, value in (("role", args.role), ("state", args.state)):
        if value is None:
            continue
        if col not in w.columns:
            raise InputError(f"--{col} {value}: the table has no '{col}' column")
        w = w[w[col] == value]
    missing = [c for c in FEATURES if c not in w.columns]
    if missing:
        raise InputError(f"{args.windows} lacks {len(missing)} feature column(s), e.g. {', '.join(missing[:5])}")
    if w.empty:
        raise InputError("no windows left after the --role / --state selection")
    if args.purpose == "calibrate" and "state" not in w.columns:
        raise InputError("--for calibrate needs a 'state' column (flow / frustration)")
    keep = ["t_start_s"] if "t_start_s" in w.columns else []
    if args.purpose == "calibrate":
        keep += ["state"] + (["block"] if "block" in w.columns else [])    # block: calibration quality check
    keep += FEATURES + [c for c in QUALITY_COLUMNS if c in w.columns]      # quality columns: monitoring flags
    rows = [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
            for r in w[keep].astype(object).to_dict(orient="records")]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"windows": rows}, indent=1))
    counts = w["state"].value_counts().to_dict() if "state" in w.columns else {}
    detail = ", ".join(f"{n} {s}" for s, n in sorted(counts.items()))
    print(f"{len(rows)} windows{f' ({detail})' if detail else ''} for /{args.purpose} -> {out}")
    if args.purpose == "detect" and counts:
        print("  state, block and role left out: the request carries no answers")
    if len(rows) > MAX_WINDOWS:
        print(f"  note: the service accepts at most {MAX_WINDOWS} windows per request")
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

    pr = sub.add_parser("preprocess", help="raw recording -> cleaned EEG (.fif), as in the study")
    pr.add_argument("--raw", required=True, help="raw recording with EEG (+ ECG, breathing), e.g. .vhdr")
    pr.add_argument("--out", required=True, help="cleaned EEG, name ending in _raw.fif")
    pr.add_argument("--crop-minutes", type=float, default=None,
                    help="keep minute 0 to this (the study used 25); default: whole recording")
    pr.add_argument("--online-reference", default=None,
                    help="reference electrode that was not recorded, added back as a channel "
                         "(default from configs/default.yaml: Fz); 'none' if it is in the data")
    pr.add_argument("--ecg-channel", default=ecg_default, help=f"ECG channel name (default {ecg_default})")
    pr.add_argument("--rsp-channel", default=rsp_default, help=f"breathing channel name (default {rsp_default})")
    pr.add_argument("--qc", help="also write the quality report as a table (.csv or .parquet)")
    pr.set_defaults(func=cmd_preprocess)

    r = sub.add_parser("run", help="whole workflow: raw recording + flow and frustration periods -> "
                                   "cleaned EEG, detector calibrated and tested on those periods")
    r.add_argument("--raw", required=True, help="raw recording with EEG, ECG and breathing, e.g. .vhdr")
    r.add_argument("--person", required=True, help="person id, e.g. sub-41")
    r.add_argument("--flow", required=True, nargs=2, type=float, metavar=("START", "END"),
                   help="flow period in recording seconds (at least 240 s; the first 240 s are used)")
    r.add_argument("--frustration", required=True, nargs=2, type=float, metavar=("START", "END"),
                   help="frustration period in recording seconds (at least 240 s; the first 240 s are used)")
    r.add_argument("--out-dir", required=True, help="folder for the cleaned EEG and the result tables")
    r.add_argument("--no-register", action="store_true", help="do not register the detector")
    r.set_defaults(func=cmd_run)
    r.add_argument("--crop-minutes", type=float, default=None,
                   help="keep minute 0 to this before cleaning (the study used 25); default: whole recording")
    r.add_argument("--online-reference", default=None,
                   help="unrecorded reference electrode, added back (default Fz); 'none' if in the data")
    r.add_argument("--ecg-channel", default=ecg_default, help=f"ECG channel name (default {ecg_default})")
    r.add_argument("--rsp-channel", default=rsp_default, help=f"breathing channel name (default {rsp_default})")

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

    j = sub.add_parser("to-json", help="window table -> request body for the web service (paste into /docs)")
    j.add_argument("--windows", required=True, help="window table (.csv or .parquet), e.g. windows.csv of flowml run")
    j.add_argument("--for", dest="purpose", required=True, choices=["calibrate", "detect"],
                   help="calibrate: keeps state (and block); detect: leaves out state, block and role")
    j.add_argument("--role", choices=["calibration", "test"], help="only these windows (column role of flowml run)")
    j.add_argument("--state", choices=["flow", "frustration"], help="only this state's windows")
    j.add_argument("--out", required=True, help="output file (.json)")
    j.set_defaults(func=cmd_to_json)

    for p in (r, c, d, i):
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
