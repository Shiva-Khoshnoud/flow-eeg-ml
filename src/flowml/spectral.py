"""EEG frequency and complexity features per window (fixed in advance, 2026-10-13).

Per window, on the clean average-referenced EEG (1-40 Hz, 250 Hz):
  Relative band power (ln of band power / 1-30 Hz power), Welch, 2-s Hann segments, 50% overlap,
  averaged over the channels of 5 regions:
      theta 4-8 Hz, alpha 8-13 Hz, beta 13-30 Hz               -> 15 features  (relpow_<band>_<region>)
  Frontal-midline theta: relative theta at Fz                   -> fm_theta
  Frontal alpha asymmetry: ln alpha power F4 - ln alpha power F3 -> faa
  Aperiodic exponent (fooof, 2-30 Hz, fixed mode, no knee) on each region's mean spectrum
                                                                -> 5 features  (aperiodic_<region>)
  Permutation entropy (order 3, delay 1, normalised) and Lempel-Ziv complexity (median split,
  normalised), computed on 10-s epochs per channel, averaged over epochs and region channels
                                                                -> 10 features (pe_<region>, lzc_<region>)
Total 32 features. Nothing above 30 Hz is used (muscle activity).
"""
import warnings

import antropy as ant
import numpy as np
# fooof 1.1 sets simplefilter('always') and warns about its deprecation on import, which overrides an
# 'ignore' filter; recording the warnings keeps them off the screen (filters are restored afterwards)
with warnings.catch_warnings(record=True):
    from fooof import FOOOF
from scipy.signal import welch

REGIONS = {
    "frontal": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"],
    "central": ["FC5", "FC1", "FC2", "FC6", "C3", "Cz", "C4"],
    "temporal": ["FT9", "FT10", "T7", "T8", "TP9", "TP10"],
    "parietal": ["CP5", "CP1", "CP2", "CP6", "P7", "P3", "Pz", "P4", "P8"],
    "occipital": ["O1", "Oz", "O2"],
}
BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
EPOCH_S = 10


def feature_names():
    names = [f"relpow_{b}_{r}" for b in BANDS for r in REGIONS] + ["fm_theta", "faa"]
    names += [f"aperiodic_{r}" for r in REGIONS]
    names += [n for r in REGIONS for n in (f"pe_{r}", f"lzc_{r}")]
    return names


def _band(f, p, lo, hi):
    m = (f >= lo) & (f < hi)
    return np.trapezoid(p[..., m], f[m], axis=-1)


def window_features(X, ch_names, sfreq):
    """X: channels x samples (one window, volts). Returns {feature: value}."""
    idx = {c: i for i, c in enumerate(ch_names)}
    f, p = welch(X, fs=sfreq, nperseg=int(2 * sfreq), noverlap=int(sfreq), window="hann")
    total = _band(f, p, 1, 30)
    out = {}
    for b, (lo, hi) in BANDS.items():
        rel = _band(f, p, lo, hi) / total
        for r, chs in REGIONS.items():
            out[f"relpow_{b}_{r}"] = float(np.log(rel[[idx[c] for c in chs]].mean()))
    out["fm_theta"] = float(np.log(_band(f, p, 4, 8)[idx["Fz"]] / total[idx["Fz"]]))
    alpha = _band(f, p, 8, 13)
    out["faa"] = float(np.log(alpha[idx["F4"]]) - np.log(alpha[idx["F3"]]))
    for r, chs in REGIONS.items():
        fm = FOOOF(aperiodic_mode="fixed", peak_width_limits=(1, 8), max_n_peaks=6, verbose=False)
        fm.fit(f, p[[idx[c] for c in chs]].mean(axis=0), [2, 30])
        out[f"aperiodic_{r}"] = float(fm.get_params("aperiodic_params", "exponent"))
    n = int(EPOCH_S * sfreq)
    n_ep = X.shape[1] // n
    pe = np.zeros((len(ch_names), n_ep)); lz = np.zeros_like(pe)
    for c in range(len(ch_names)):
        for e in range(n_ep):
            x = X[c, e * n:(e + 1) * n]
            pe[c, e] = ant.perm_entropy(x, order=3, delay=1, normalize=True)
            lz[c, e] = ant.lziv_complexity((x > np.median(x)).astype(int), normalize=True)
    for r, chs in REGIONS.items():
        ii = [idx[c] for c in chs]
        out[f"pe_{r}"] = float(pe[ii].mean())
        out[f"lzc_{r}"] = float(lz[ii].mean())
    return out
