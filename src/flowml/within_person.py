"""Within-person (calibrate-then-detect) analysis with a block-identity control (2026-10-13).

Periods per participant (4 min each): flow, frustration, and two unlabelled gameplay periods
(ctrl_a earlier, ctrl_b later) chosen so their distance matches the flow-frustration distance.
Each period -> 3 blocks of 60 s at 0-60, 90-150, 180-240 s (30-s gaps between blocks).
Within each participant: train on 2 + 2 blocks, test on the remaining 1 + 1, all 3 x 3 = 9
combinations; StandardScaler + logistic regression (C = 0.1) fitted on the 4 training blocks only.
The same procedure is run for flow vs frustration and for ctrl_a vs ctrl_b.
"""
import numpy as np
import neurokit2 as nk
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from flowml.physio import clean_rr, lf_hf, time_domain

BLOCKS = [(0, 60), (90, 150), (180, 240)]
PERIOD_S = 240


def control_periods(seg_subject, session_minutes):
    """Two non-overlapping fully unlabelled 4-min periods (whole-minute starts) whose distance is
    closest to the flow-frustration distance. Returns (start_a, start_b) in minutes."""
    occ = np.zeros(session_minutes * 60, bool)
    for _, r in seg_subject.iterrows():
        occ[int(r.start_min * 60):int(r.end_min * 60)] = True
    starts = [m for m in range(session_minutes - 3) if not occ[m * 60:(m + 4) * 60].any()]
    pairs = [(a, b) for a in starts for b in starts if b >= a + 4]
    if not pairs:
        return None
    st = seg_subject.set_index("state")["start_min"]
    gap = abs(st["flow"] - st["frustration"])
    return min(pairs, key=lambda p: (abs((p[1] - p[0]) - gap), p[0]))


def period_physio_blocks(ecg, rsp, sfreq):
    """Physio features for the 3 blocks of one 4-min period (signals cut to the period)."""
    _, info = nk.ecg_peaks(nk.ecg_clean(ecg, sampling_rate=sfreq), sampling_rate=sfreq)
    rr, t, ok = clean_rr(np.asarray(info["ECG_R_Peaks"]), sfreq)
    sig, _ = nk.rsp_process(rsp, sampling_rate=sfreq)
    rate, amp = sig["RSP_Rate"].to_numpy(), sig["RSP_Amplitude"].to_numpy()
    rows = []
    for a, b in BLOCKS:
        m = (t >= a) & (t < b)
        i0, i1 = int(a * sfreq), int(b * sfreq)
        rows.append({**time_domain(rr[m], ok[m]), **lf_hf(rr, t, ok, a, b),
                     "rsp_rate": np.nanmean(rate[i0:i1]), "rsp_amp": np.nanmean(amp[i0:i1]),
                     "rsp_rate_sd": np.nanstd(rate[i0:i1])})
    return rows


def within_person_scores(d, cols, classes, C=0.1):
    """d: the 6 blocks (3 per class) of one participant. Returns block accuracy and paired
    accuracy over the 9 leave-one-block-per-class-out folds."""
    a = d[d["period"] == classes[0]].reset_index(drop=True)
    b = d[d["period"] == classes[1]].reset_index(drop=True)
    acc, paired = [], []
    for i in range(len(a)):
        for j in range(len(b)):
            tr = pd.concat([a.drop(i), b.drop(j)])
            y = (tr["period"] == classes[0]).astype(int).to_numpy()
            X = tr[cols].to_numpy(float)
            mu = np.nanmean(X, axis=0)
            X = np.where(np.isnan(X), mu, X)
            model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000)).fit(X, y)
            te = np.vstack([a.loc[[i], cols].to_numpy(float), b.loc[[j], cols].to_numpy(float)])
            te = np.where(np.isnan(te), mu, te)
            p = model.predict_proba(te)[:, 1]
            acc.append(((p[0] > 0.5) + (p[1] <= 0.5)) / 2)
            paired.append(1.0 if p[0] > p[1] else (0.5 if p[0] == p[1] else 0.0))
    return float(np.mean(acc)), float(np.mean(paired))
