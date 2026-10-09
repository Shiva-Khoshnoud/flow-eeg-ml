"""Microstate templates and per-chunk microstate features.

Leakage rule: templates used to compute features for a test participant are always
fitted on *other* participants (the training folds). Templates are fitted on GFP peaks
pooled across all three states, so they never see the labels.
"""
import numpy as np
import pandas as pd
import mne
from pycrostates.cluster import ModKMeans
from pycrostates.io import ChData
from pycrostates.preprocessing import extract_gfp_peaks
from scipy.optimize import linear_sum_assignment

from flowml.config import PROJECT_ROOT
from flowml.segments import cut_segments

PARAMETERS = ["gev", "mean_duration_s", "occurrence_per_s", "coverage"]


def load_segment_raws(subject, seg, cfg):
    """Clean recording -> EEG only -> microstate band-pass -> the subject's three 4-min segments
    -> (optional) Cartool-style spatial filter on each segment."""
    f = PROJECT_ROOT / cfg["data"]["processed_dir"] / f"sub-{subject:02d}_clean_raw.fif"
    raw = mne.io.read_raw_fif(f, preload=True, verbose="error").pick("eeg")
    lo, hi = cfg["features"]["microstate_band"]
    raw.filter(lo, hi, verbose="error")
    parts = cut_segments(raw, seg[seg["subject"] == subject])
    if cfg["features"].get("spatial_filter", False):
        for r in parts.values():
            spatial_filter(r)
    return parts


CARTOOL_CODES = {"boredom": "BD", "flow": "FL", "frustration": "FR"}


def load_cartool_segments(subject, cfg):
    """Shiva's cleaned Cartool input files (EEGLAB: AMICA + ICLabel + dipole rejection, 1-40 Hz,
    250 Hz, average reference): data/raw/cartool_bdf/G{subject:02d}2{BD|FL|FR}.bdf.
    If a Cartool marker file (.bdf.mrk) exists, everything from the marker onwards is cut off
    (it marks a corrupted final second). Spatial filter applied as in Cartool."""
    folder = PROJECT_ROOT / cfg["data"]["cartool_dir"]
    out = {}
    for state, code in CARTOOL_CODES.items():
        f = folder / f"G{subject:02d}2{code}.bdf"
        raw = mne.io.read_raw_bdf(f, preload=True, exclude=["Status"], verbose="error")
        mrk = f.with_name(f.name + ".mrk")
        if mrk.exists():
            start = int(mrk.read_text().split()[1])          # 'TL02' then '<from> <to> "Marker"'
            raw.crop(0, (start - 1) / raw.info["sfreq"])
        raw.set_montage(cfg["preprocess"]["montage"], on_missing="raise", verbose="error")
        if cfg["features"].get("spatial_filter", False):
            spatial_filter(raw)
        out[state] = raw
    return out


def spatial_filter(raw):
    """Cartool's 'Spatial Interseptile Weighted Mean' filter (as ported in pycrostates'
    apply_spatial_filter, Michel & Brunet 2019), applied in place to every time point:
    each electrode is replaced by a weighted mean of itself and its neighbours after dropping
    the single highest and single lowest neighbour value; weights come from the spherical
    spline interpolation matrix. Differs from pycrostates only in dropping exactly one
    max and one min when values are tied (pycrostates crashes on ties)."""
    from mne.channels.interpolation import _make_interpolation_matrix
    picks = mne.pick_types(raw.info, eeg=True)
    info = mne.pick_info(raw.info, picks)
    adjacency, _ = mne.channels.find_ch_adjacency(info, "eeg")
    adjacency = adjacency.toarray().astype(bool)
    pos = np.array([info["chs"][i]["loc"][:3] for i in range(len(picks))])
    _, origin, _ = mne.bem.fit_sphere_to_headshape(info, units="m", verbose="error")
    W = _make_interpolation_matrix(pos - origin, pos - origin)
    data = raw.get_data(picks=picks)
    out = data.copy()
    for c in range(len(picks)):
        nb = np.flatnonzero(adjacency[c])
        if len(nb) <= 3:
            continue
        V = data[nb]
        keep = np.ones(V.shape, dtype=bool)
        cols = np.arange(V.shape[1])
        keep[V.argmax(axis=0), cols] = False
        keep[V.argmin(axis=0), cols] = False
        w = W[nb, c][:, None] * keep
        out[c] = (w * V).sum(axis=0) / w.sum(axis=0)
    raw._data[picks] = out
    return raw


def _kmeans(X, info, k, n_init, seed):
    """Modified k-means (polarity ignored) on columns of X (channels x maps/peaks)."""
    ms = ModKMeans(n_clusters=k, n_init=n_init, random_state=seed)
    ms.fit(ChData(X, info), n_jobs=1, verbose="error")
    return ms.cluster_centers_


def individual_maps(segment_raws, fcfg, seed):
    """Step 1 (Cartool 'individual segmentation'): k maps per state for one subject,
    each fitted on that segment's GFP peaks only. Uses no other subject's data."""
    out = {}
    for state, raw in segment_raws.items():
        peaks = extract_gfp_peaks(raw, verbose="error").get_data()
        out[state] = _kmeans(peaks, raw.info, fcfg["n_microstates"], fcfg["n_init_individual"], seed)
    return out


def group_maps(indiv, subjects, info, fcfg, seed):
    """Step 2 (Cartool 'group segmentation per condition'): cluster the individual maps of the
    given subjects, separately per state. Step 3: cluster the three state map sets into
    one combined set. Returns (combined maps, {state: maps})."""
    k = fcfg["n_microstates"]
    per_state = {}
    for state in indiv[subjects[0]]:
        X = np.concatenate([indiv[s][state] for s in subjects]).T
        per_state[state] = _kmeans(X, info, k, fcfg["n_init_group"], seed)
    combined = _kmeans(np.concatenate(list(per_state.values())).T, info, k, fcfg["n_init_group"], seed)
    return combined, per_state


def spatial_corr(a, b):
    """Absolute spatial correlation between maps (rows), ignoring polarity."""
    a = (a - a.mean(1, keepdims=True)) / a.std(1, keepdims=True)
    b = (b - b.mean(1, keepdims=True)) / b.std(1, keepdims=True)
    return np.abs(a @ b.T) / a.shape[1]


def match_to_reference(maps, reference_maps):
    """Reorder maps so map i is the best one-to-one match of reference map i (polarity ignored)
    and flip polarity to agree with the reference. Returns (reordered maps, matched |r| per map)."""
    corr = spatial_corr(reference_maps, maps)
    ref_idx, fit_idx = linear_sum_assignment(-corr)
    order = fit_idx[np.argsort(ref_idx)]
    out = maps[order].copy()
    for i in range(len(out)):
        if np.dot(out[i] - out[i].mean(), reference_maps[i] - reference_maps[i].mean()) < 0:
            out[i] = -out[i]
    return out, corr[np.arange(len(out)), order]


def backfit(X, maps, min_corr, reject_up_to):
    """Assign a map to every sample, following the Cartool settings of the paper.

    X: channels x samples (average-referenced). maps: n_maps x channels.
    1. label = map with the highest |spatial correlation| (polarity ignored);
    2. samples whose best |correlation| is below min_corr get no label (-1);
    3. labelled runs of reject_up_to samples or fewer (Cartool: "rejecting segments less or equal
       to") are split between their neighbours:
       each sample goes to whichever neighbouring map it correlates with better.
       Repeated until no short runs are left. Unlabelled runs are left alone.
    Returns (labels, |corr| of every map at every sample).
    """
    Xc = X - X.mean(axis=0)
    Xc = Xc / (np.linalg.norm(Xc, axis=0) + 1e-30)
    M = maps - maps.mean(axis=1, keepdims=True)
    M = M / np.linalg.norm(M, axis=1, keepdims=True)
    corr = np.abs(M @ Xc)
    labels = corr.argmax(axis=0)
    labels[corr.max(axis=0) < min_corr] = -1
    for _ in range(100):
        starts, lengths = _runs(labels)
        short = [(st, ln) for st, ln in zip(starts, lengths) if ln <= reject_up_to and labels[st] >= 0]
        if not short:
            break
        for st, ln in short:
            left = labels[st - 1] if st > 0 else -1
            right = labels[st + ln] if st + ln < len(labels) else -1
            for t in range(st, st + ln):
                options = [m for m in (left, right) if m >= 0]
                labels[t] = max(options, key=lambda m: corr[m, t]) if options else -1
    return labels, corr


def _runs(labels):
    """Start index and length of each run of identical labels."""
    change = np.flatnonzero(np.diff(labels)) + 1
    starts = np.concatenate([[0], change])
    lengths = np.diff(np.concatenate([starts, [len(labels)]]))
    return starts, lengths


def segment_parameters(labels, corr, X, n_maps, sfreq):
    """Per map: GEV, mean duration (s), occurrence (per s), coverage (fraction of time).
    Runs touching the start or end of the chunk are cut off, so they are left out of
    mean duration and occurrence (they still count for coverage and GEV)."""
    gfp2 = X.std(axis=0) ** 2
    starts, lengths = _runs(labels)
    inner = (starts > 0) & (starts + lengths < len(labels))
    total_s = len(labels) / sfreq
    out = {}
    for m in range(n_maps):
        on = labels == m
        runs = lengths[(labels[starts] == m) & inner]
        out[m] = {
            "gev": float(np.sum(gfp2[on] * corr[m, on] ** 2) / np.sum(gfp2)),
            "mean_duration_s": float(runs.mean() / sfreq) if len(runs) else 0.0,
            "occurrence_per_s": float(len(runs) / total_s),
            "coverage": float(on.mean()),
        }
    return out


def chunk_features(maps, names, segment_raws, fcfg):
    """Back-fit maps to each 30-s chunk; one row of features per chunk."""
    rows = []
    for state, raw in segment_raws.items():
        X_all = raw.get_data()
        sf = raw.info["sfreq"]
        n = int(fcfg["chunk_s"] * sf)
        for c in range(X_all.shape[1] // n):
            X = X_all[:, c * n:(c + 1) * n]
            labels, corr = backfit(X, maps, fcfg["min_corr"], fcfg["reject_segments_up_to"])
            params = segment_parameters(labels, corr, X, len(names), sf)
            row = {"state": state, "chunk": c, "unlabelled": float((labels < 0).mean())}
            for i, name in enumerate(names):
                for key, val in params[i].items():
                    row[f"{name}_{key}"] = val
            rows.append(row)
    return pd.DataFrame(rows)


def feature_columns(names):
    return [f"{n}_{p}" for n in names for p in PARAMETERS]
