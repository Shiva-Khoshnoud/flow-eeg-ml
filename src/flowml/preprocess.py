"""Turn one raw recording (BrainVision, or a combined EEGLAB recording) into clean, average-referenced EEG.

Order of steps (each one is a small function so it can be tested on its own):
load -> add the online reference back -> crop to the session -> filter -> resample
-> find bad channels -> ASR -> ICA + ICLabel -> interpolate bad channels -> average reference
-> optional: mark remaining extreme 1-s windows as BAD (off by default, see config)
"""
from pathlib import Path

import mne
import numpy as np

from flowml.config import PROJECT_ROOT


class PreprocessError(ValueError):
    """Raised when a recording cannot be used."""


def find_recording(raw_dir, subject):
    """Find the recording of one subject: the BrainVision header (e.g. data/raw/P05/G_0005_2.vhdr) or,
    if there is none, the combined EEGLAB export (data/raw/P36/G_36_2_combined_raw.fif, written by
    scripts/convert_eeglab_recordings.py for participants without BrainVision files).

    Folder names are matched without caring about upper/lower case (there is a 'p33').
    """
    raw_dir = Path(raw_dir)
    folders = [p for p in raw_dir.iterdir() if p.is_dir() and p.name.upper() == f"P{subject:02d}"]
    if not folders:
        raise PreprocessError(f"subject {subject}: no folder P{subject:02d} in {raw_dir}")
    headers = sorted(folders[0].glob("*.vhdr"))
    if not headers:
        headers = sorted(folders[0].glob("*_combined_raw.fif"))
    if len(headers) != 1:
        raise PreprocessError(f"subject {subject}: expected 1 .vhdr (or *_combined_raw.fif) file, found {len(headers)}")
    return headers[0]


find_vhdr = find_recording   # old name, kept for existing callers


def load_raw(vhdr, pp):
    """Read the recording (BrainVision .vhdr, or any format MNE reads by extension), label the extra
    channels, add the reference electrode back."""
    vhdr = Path(vhdr)
    if vhdr.suffix.lower() == ".vhdr":
        raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose="error")
    else:
        raw = mne.io.read_raw(vhdr, preload=True, verbose="error")
    raw.set_channel_types({ch: t for ch, t in pp["extra_channels"].items() if ch in raw.ch_names})
    raw.pick(["eeg", "ecg"])                      # drop respiration; keep ECG for checks
    if pp["online_reference"]:
        # The reference electrode was not recorded (it is zero by definition).
        # Adding it back as a flat channel gives it a real value after re-referencing.
        mne.add_reference_channels(raw, pp["online_reference"], copy=False)
    raw.set_montage(pp["montage"], on_missing="raise")
    return raw


def crop_session(raw, session_minutes):
    """Keep exactly the game session: minute 0 to session_minutes."""
    tmax = session_minutes * 60
    if raw.times[-1] < tmax - 1 / raw.info["sfreq"]:
        raise PreprocessError(f"recording is {raw.times[-1] / 60:.2f} min, need {session_minutes}")
    return raw.crop(0, tmax, include_tmax=False)


def filter_and_resample(raw, pp):
    raw.filter(pp["l_freq"], pp["h_freq"], picks="eeg", verbose="error")
    if pp["notch"]:
        raw.notch_filter(pp["notch"], picks="eeg", verbose="error")
    raw.resample(pp["resample_hz"], verbose="error")
    return raw


def _robust_z(v):
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826
    return (v - med) / mad


def _window_sd(x, n):
    """Median over 1-s windows of each channel's SD: ignores short bursts such as blinks."""
    n_win = x.shape[1] // n
    return np.median(x[:, :n_win * n].reshape(len(x), n_win, n).std(axis=2), axis=1)


def find_bad_channels(raw, pp):
    """Mark channels as bad with three simple rules. The reference channel is never marked bad.
    1. flat:   typical SD below pp['flat_uv'] µV, on the data as recorded
    2. noisy:  robust z of the typical 20-40 Hz SD above pp['bad_z'] (high-frequency noise,
               e.g. a poor contact; broadband SD is not used because eye movements make
               Fp1/Fp2 large without the electrodes being bad)
    3. alone:  highest correlation with any other channel below pp['min_corr']
               (a working electrode always resembles at least one neighbour)
    Rules 2-3 use an average-referenced copy: against Fz, channels next to Fz are tiny and
    would look 'alone' for no reason. 'Typical SD' = median over 1-s windows.
    """
    picks = [ch for ch in raw.copy().pick("eeg").ch_names if ch != pp["online_reference"]]
    n = int(raw.info["sfreq"])
    flat_sd = _window_sd(raw.get_data(picks=picks) * 1e6, n)
    tmp = raw.copy().pick("eeg").set_eeg_reference("average", verbose="error")
    x = tmp.get_data(picks=picks) * 1e6
    hf_sd = _window_sd(mne.filter.filter_data(x, raw.info["sfreq"], 20, 40, verbose="error"), n)
    corr = np.corrcoef(x)
    np.fill_diagonal(corr, np.nan)
    max_corr = np.nanmax(corr, axis=1)
    bad = (flat_sd < pp["flat_uv"]) | (_robust_z(hf_sd) > pp["bad_z"]) | (max_corr < pp["min_corr"])
    return [ch for ch, b in zip(picks, bad) if b]


def run_asr(raw, pp):
    """Artifact Subspace Reconstruction: repairs short high-amplitude bursts.
    It learns what 'clean' looks like from the cleanest windows of this same recording,
    then reconstructs any 0.5-s window whose components exceed cutoff x clean SD."""
    from meegkit.asr import ASR
    good = [ch for ch in raw.copy().pick("eeg").ch_names
            if ch not in raw.info["bads"] and ch != pp["online_reference"]]
    idx = [raw.ch_names.index(ch) for ch in good]
    x = raw.get_data(picks=idx)
    asr = ASR(sfreq=raw.info["sfreq"], cutoff=pp["asr_cutoff"])
    asr.fit(x)
    y = np.empty_like(x)
    step = int(60 * raw.info["sfreq"])                      # process one minute at a time
    for i in range(0, x.shape[1], step):
        y[:, i:i + step] = asr.transform(x[:, i:i + step])
    raw._data[idx] = y
    raw.info["description"] = f"ASR cutoff {pp['asr_cutoff']}"
    return raw


def run_ica(raw, pp):
    """ICA (extended infomax via Picard) + ICLabel; remove clear non-brain components."""
    from mne_icalabel import label_components
    tmp = raw.copy().set_eeg_reference("average", verbose="error")   # ICLabel expects average ref
    good = [ch for ch in tmp.copy().pick("eeg").ch_names if ch not in tmp.info["bads"]]
    n = len(good) - 1                                               # average ref removes one rank
    ica = mne.preprocessing.ICA(n_components=n, method="picard", max_iter=pp["ica_max_iter"],
                                fit_params=dict(ortho=False, extended=True),
                                random_state=pp["seed"], verbose="error")
    ica.fit(tmp, picks=good, verbose="error")
    labels = label_components(tmp, ica, method="iclabel")
    remove = [i for i, (lab, p) in enumerate(zip(labels["labels"], labels["y_pred_proba"]))
              if lab in pp["iclabel_remove"] and p >= pp["iclabel_threshold"]]
    ica.exclude = remove
    ica.apply(tmp, verbose="error")
    return tmp, ica, labels


def mark_bad_windows(raw, pp):
    """Last safety net: label every 1-s window where any EEG channel still exceeds
    pp['max_abs_uv'] µV as 'BAD_amplitude'. Nothing is deleted; later steps skip these
    windows (MNE functions do this automatically for annotations starting with 'BAD').
    Returns the fraction of the recording that was marked."""
    sf = raw.info["sfreq"]
    n = int(sf)
    x = np.abs(raw.get_data(picks="eeg")) * 1e6
    n_win = x.shape[1] // n
    peak = x[:, :n_win * n].reshape(len(x), n_win, n).max(axis=(0, 2))
    bad_win = np.where(peak > pp["max_abs_uv"])[0]
    if len(bad_win):
        raw.annotations.append(onset=bad_win * 1.0 + raw.first_time, duration=1.0,
                               description="BAD_amplitude")
    return len(bad_win) / n_win


def preprocess_subject(subject, cfg):
    """Full pipeline for one study subject (found in data/raw, cropped to the session).
    Returns (clean_raw, qc_dict)."""
    d = cfg["data"]
    vhdr = find_recording(PROJECT_ROOT / d["raw_dir"], subject)
    try:
        clean, qc = preprocess_recording(vhdr, cfg["preprocess"], session_minutes=d["session_minutes"])
    except PreprocessError as e:
        raise PreprocessError(f"subject {subject}: {e}") from None
    return clean, {"subject": subject, **qc}


def preprocess_recording(path, pp, session_minutes=None):
    """Full pipeline for one recording file (also used by `flowml preprocess`). With session_minutes,
    keep minute 0 to session_minutes. Returns (clean_raw, qc_dict)."""
    vhdr = Path(path)
    raw = load_raw(vhdr, pp)
    if session_minutes:
        raw = crop_session(raw, session_minutes)
    raw = filter_and_resample(raw, pp)
    raw.info["bads"] = find_bad_channels(raw, pp)
    if len(raw.info["bads"]) > pp["max_bad_channels"]:
        raise PreprocessError(f"{len(raw.info['bads'])} bad channels {raw.info['bads']} "
                              f"(more than {pp['max_bad_channels']})")
    raw = run_asr(raw, pp)
    clean, ica, labels = run_ica(raw, pp)
    bads = list(clean.info["bads"])
    clean.interpolate_bads(reset_bads=True, verbose="error")
    clean.set_eeg_reference("average", verbose="error")
    bad_fraction = mark_bad_windows(clean, pp) if pp["max_abs_uv"] else 0.0
    qc = {
        "file": vhdr.name,
        "minutes": round(clean.times[-1] / 60, 3),
        "bad_channels": ",".join(bads),
        "n_bad_channels": len(bads),
        "n_ica": ica.n_components_,
        "n_ica_removed": len(ica.exclude),
        "pct_bad_time": round(100 * bad_fraction, 2),
        "ica_removed": ",".join(f"{labels['labels'][i]}:{labels['y_pred_proba'][i]:.2f}" for i in ica.exclude),
    }
    return clean, qc
