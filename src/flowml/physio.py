"""Heart (ECG) and respiration (RP) features per 30-s chunk.

Read from the raw BrainVision files (1000 Hz; preprocessing drops RP; participants 36, 43, 44 from their
combined EEGLAB export at 250 Hz, see flowml.eeglab_io), session cropped exactly
as for the EEG, cut into the same three 4-min segments and the same 30-s chunks.

ECG (per chunk, from R-peaks detected on the whole 4-min segment with neurokit2):
  hr_mean (bpm), rmssd (ms), sdnn (ms), pnn50 (%)          from beats inside the chunk
  ln_lf, ln_hf (ln ms^2)                                    LF 0.04-0.15 Hz, HF 0.15-0.40 Hz
      -> spectral power needs more than 30 s (one LF cycle lasts up to 25 s), so LF/HF are
         computed on a 120-s window centred on the chunk, kept inside the same segment.
  RR quality: intervals outside 0.3-2.0 s or differing > 20% from the local median are
  rejected; ecg_bad_pct = share of rejected intervals in the chunk.
Respiration (per chunk, neurokit2 rsp_process):
  rsp_rate (breaths/min), rsp_amp (signal units), rsp_rate_sd (SD of breath-to-breath rate)
"""
import mne
import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import welch

from flowml.config import PROJECT_ROOT
from flowml.preprocess import crop_session, find_recording
from flowml.segments import cut_segments

ECG_FEATURES = ["hr_mean", "rmssd", "sdnn", "pnn50", "ln_lf", "ln_hf"]
RSP_FEATURES = ["rsp_rate", "rsp_amp", "rsp_rate_sd"]
PHYSIO_FEATURES = ECG_FEATURES + RSP_FEATURES


def load_physio_segments(subject, seg, cfg):
    """{state: (ecg, rsp, sfreq)} for one participant's three 4-min segments (raw signals)."""
    d = cfg["data"]
    path = find_recording(PROJECT_ROOT / d["raw_dir"], subject)   # BrainVision (1000 Hz) or combined EEGLAB export (250 Hz)
    raw = mne.io.read_raw(path, preload=False, verbose="error")
    raw.pick(["ECG", "RP"]).load_data(verbose="error")
    raw = crop_session(raw, d["session_minutes"])
    parts = cut_segments(raw, seg[seg["subject"] == subject])
    return {s: (r.get_data(picks="ECG")[0], r.get_data(picks="RP")[0], r.info["sfreq"])
            for s, r in parts.items()}


def clean_rr(peaks, sfreq, lo=0.3, hi=2.0, rel=0.2):
    """RR intervals (s) between successive R-peaks, their times (s, at the 2nd peak) and a
    validity mask (plausible range and within rel of the 5-beat running median)."""
    t = peaks / sfreq
    rr = np.diff(t)
    med = pd.Series(rr).rolling(5, center=True, min_periods=1).median().to_numpy()
    ok = (rr >= lo) & (rr <= hi) & (np.abs(rr - med) <= rel * med)
    return rr, t[1:], ok


def time_domain(rr, ok):
    """HR and time-domain HRV from valid intervals; successive differences only between
    two valid neighbouring intervals."""
    v = rr[ok]
    if len(v) < 5:
        return dict(hr_mean=np.nan, rmssd=np.nan, sdnn=np.nan, pnn50=np.nan)
    pair = ok[1:] & ok[:-1]
    dif = np.diff(rr)[pair] * 1000
    return dict(hr_mean=60 / v.mean(), rmssd=np.sqrt(np.mean(dif ** 2)) if len(dif) else np.nan,
                sdnn=v.std(ddof=1) * 1000, pnn50=100 * np.mean(np.abs(dif) > 50) if len(dif) else np.nan)


def lf_hf(rr, t, ok, t0, t1, fs=4.0):
    """ln LF and ln HF power (ms^2) of the valid RR series between t0 and t1 (s)."""
    m = ok & (t >= t0) & (t < t1)
    if m.sum() < 20:
        return dict(ln_lf=np.nan, ln_hf=np.nan)
    tt = np.arange(t[m][0], t[m][-1], 1 / fs)
    x = interp1d(t[m], rr[m] * 1000, kind="cubic")(tt)
    f, p = welch(x - x.mean(), fs=fs, nperseg=min(len(x), int(64 * fs)), detrend="linear")
    band = lambda a, b: np.trapezoid(p[(f >= a) & (f < b)], f[(f >= a) & (f < b)])
    return dict(ln_lf=np.log(band(0.04, 0.15)), ln_hf=np.log(band(0.15, 0.40)))


def chunk_physio_features(ecg, rsp, sfreq, chunk_s=30, spectral_s=120):
    """Feature rows for every 30-s chunk of one 4-min segment."""
    _, info = nk.ecg_peaks(nk.ecg_clean(ecg, sampling_rate=sfreq), sampling_rate=sfreq)
    peaks = np.asarray(info["ECG_R_Peaks"])
    rr, t, ok = clean_rr(peaks, sfreq)
    rsp_sig, _ = nk.rsp_process(rsp, sampling_rate=sfreq)
    rate, amp = rsp_sig["RSP_Rate"].to_numpy(), rsp_sig["RSP_Amplitude"].to_numpy()
    seg_len = len(ecg) / sfreq
    rows = []
    for c in range(int(seg_len // chunk_s)):
        a, b = c * chunk_s, (c + 1) * chunk_s
        m = (t >= a) & (t < b)
        mid = (a + b) / 2
        w0 = min(max(0, mid - spectral_s / 2), max(0, seg_len - spectral_s))
        i0, i1 = int(a * sfreq), int(b * sfreq)
        r = rate[i0:i1]
        row = {"chunk": c, **time_domain(rr[m], ok[m]), **lf_hf(rr, t, ok, w0, w0 + spectral_s),
               "rsp_rate": np.nanmean(r), "rsp_amp": np.nanmean(amp[i0:i1]), "rsp_rate_sd": np.nanstd(r),
               "ecg_bad_pct": 100 * (1 - ok[m].mean()) if m.any() else 100.0, "n_beats": int(m.sum())}
        rows.append(row)
    return rows


def subject_physio_features(subject, seg, cfg, window_s=None):
    """Feature rows per window (default 30-s chunks; 'chunk' = window index). For windows of
    120 s or longer, LF/HF are computed on the window itself."""
    window_s = window_s or cfg["features"]["chunk_s"]
    out = []
    for state, (ecg, rsp, sfreq) in load_physio_segments(subject, seg, cfg).items():
        for row in chunk_physio_features(ecg, rsp, sfreq, window_s, spectral_s=max(120, window_s)):
            out.append({"subject": subject, "state": state, **row})
    return pd.DataFrame(out)
