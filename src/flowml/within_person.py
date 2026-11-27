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


# ---------------------------------------------------------------- 10-s windows (2026-10-27)
# Each 60-s block is cut into six 10-s windows. Models are trained on the windows of 2 + 2 blocks and
# tested on the windows of the held-out 1 + 1 blocks (same 9 folds as above); window probabilities
# are averaged per block for the paired accuracy, so results stay comparable with the 60-s analysis.
WIN_S = 10
CONTEXT_S = 30
WIN_PHYSIO = ["hr_mean", "hr_sd", "rmssd", "rsp_rate", "rsp_amp", "rsp_rate_sd_30s"]


def context_span(w0, lo, hi, win_s=WIN_S, context_s=CONTEXT_S):
    """(start, length) in s of the context for breathing-rate variability: centred on the window
    [w0, w0 + win_s), shifted to stay inside [lo, hi]; spans shorter than context_s use the whole span."""
    length = min(context_s, hi - lo)
    return min(max(lo, w0 + win_s / 2 - length / 2), hi - length), length


def physio_window_rows(ecg, rsp, sfreq, spans, win_s=WIN_S, context_s=CONTEXT_S):
    """Heart and breathing features for 10-s windows of one continuous recording.
    spans: list of (window start, lo, hi) in seconds; the 30-s context for breathing-rate variability
    is centred on the window and shifted to stay inside [lo, hi] (context_span).
    hr_mean, hr_sd (SD of beat-to-beat heart rate), rmssd, rsp_rate and rsp_amp on the window itself.
    Also ecg_rejected_pct: share of the window's beat intervals rejected by clean_rr (a signal-quality
    value for monitoring, not a model feature; 100 if no beat was found)."""
    _, info = nk.ecg_peaks(nk.ecg_clean(ecg, sampling_rate=sfreq), sampling_rate=sfreq)
    rr, t, ok = clean_rr(np.asarray(info["ECG_R_Peaks"]), sfreq)
    sig, _ = nk.rsp_process(rsp, sampling_rate=sfreq)
    rate, amp = sig["RSP_Rate"].to_numpy(), sig["RSP_Amplitude"].to_numpy()
    rows = []
    for w0, lo, hi in spans:
        m = (t >= w0) & (t < w0 + win_s)
        td = time_domain(rr[m], ok[m])
        hr = 60 / rr[m][ok[m]]
        c0, c_len = context_span(w0, lo, hi, win_s, context_s)
        rows.append({"hr_mean": td["hr_mean"],
                     "hr_sd": float(np.std(hr, ddof=1)) if len(hr) >= 5 else np.nan,
                     "rmssd": td["rmssd"],
                     "rsp_rate": float(np.nanmean(rate[int(w0 * sfreq):int((w0 + win_s) * sfreq)])),
                     "rsp_amp": float(np.nanmean(amp[int(w0 * sfreq):int((w0 + win_s) * sfreq)])),
                     "rsp_rate_sd_30s": float(np.nanstd(rate[int(c0 * sfreq):int((c0 + c_len) * sfreq)])),
                     "ecg_rejected_pct": float(100 * (1 - ok[m].mean())) if m.any() else 100.0})
    return rows


def window_physio(ecg, rsp, sfreq, win_s=WIN_S, context_s=CONTEXT_S):
    """Heart and breathing features for every 10-s window of the 3 blocks of one 4-min segment;
    the 30-s context stays inside the window's 60-s block (see physio_window_rows)."""
    spans, ids = [], []
    for k, (a, b) in enumerate(BLOCKS):
        for w in range(int((b - a) // win_s)):
            spans.append((a + w * win_s, a, b)); ids.append({"block": k, "window": w})
    return [{**i, **r} for i, r in zip(ids, physio_window_rows(ecg, rsp, sfreq, spans, win_s, context_s))]


def make_classifier(name, seed=42):
    """The three classifiers compared (fixed settings, no tuning); all start with standardisation."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    models = {"logreg": LogisticRegression(C=0.1, max_iter=1000),
              "svm_rbf": SVC(C=1.0, kernel="rbf", gamma="scale"),
              "random_forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1)}
    return make_pipeline(StandardScaler(), models[name])


def _flow_score(model, X):
    """Higher = more flow-like (probability for logreg / forest, decision value for the SVM)."""
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)


def window_scores(d, cols, classifier, classes=("flow", "frustration"), seed=42):
    """d: the windows of one participant (columns period, block, window + features).
    Returns paired accuracy (window scores averaged per block) and window AUC (12 test windows,
    6 per class), each averaged over the 9 folds."""
    from sklearn.metrics import roc_auc_score
    paired, auc = [], []
    for i in range(len(BLOCKS)):
        for j in range(len(BLOCKS)):
            test = ((d["period"] == classes[0]) & (d["block"] == i)) | ((d["period"] == classes[1]) & (d["block"] == j))
            train = ((d["period"] == classes[0]) & (d["block"] != i)) | ((d["period"] == classes[1]) & (d["block"] != j))
            Xtr = d.loc[train, cols].to_numpy(float)
            mu = np.nanmean(Xtr, axis=0)
            Xtr = np.where(np.isnan(Xtr), mu, Xtr)
            ytr = (d.loc[train, "period"] == classes[0]).to_numpy(int)
            model = make_classifier(classifier, seed).fit(Xtr, ytr)
            te = d.loc[test]
            s = _flow_score(model, np.where(np.isnan(te[cols].to_numpy(float)), mu, te[cols].to_numpy(float)))
            is_a = (te["period"] == classes[0]).to_numpy()
            sa, sb = s[is_a].mean(), s[~is_a].mean()
            paired.append(1.0 if sa > sb else (0.5 if sa == sb else 0.0))
            auc.append(roc_auc_score(is_a, s))
    return float(np.mean(paired)), float(np.mean(auc))
