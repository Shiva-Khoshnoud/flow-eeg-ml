"""Within-person (calibrate-then-detect) flow vs frustration (2026-10-13).

Each participant's 4-min flow and frustration segments -> 3 blocks of 60 s at 0-60, 90-150 and
180-240 s (30-s gaps between blocks). Within each participant: train on 2 + 2 blocks, test on the
remaining 1 + 1, all 3 x 3 = 9 combinations; StandardScaler + logistic regression (C = 0.1)
fitted on the 4 training blocks only.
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


def period_physio_blocks(ecg, rsp, sfreq):
    """Physio features for the 3 blocks of one 4-min segment (signals cut to the segment)."""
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
