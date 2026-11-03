"""Synthetic recordings in the study's layout, for testing the flowml command-line tool (2026-11-03).

31 EEG channels (the study's names; Fz is the unrecorded reference), ECG and RP, as an MNE Raw.
EEG = 4 shared 1-40 Hz sources mixed into the channels plus channel noise, so channels correlate like
real EEG. A known difference can be built into the flow period: a faster heart rate and extra 6-Hz
theta at central sites. With both set to 0, flow and frustration do not differ and the detector
should score at chance. Synthetic data test the software, not whether flow can be detected.
"""
import numpy as np

EEG_CHANNELS = ["Fp1", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7", "TP9", "CP5", "CP1", "Pz", "P3", "P7",
                "O1", "Oz", "O2", "P4", "P8", "TP10", "CP6", "CP2", "Cz", "C4", "T8", "FT10", "FC6", "FC2",
                "F4", "F8", "Fp2"]
CENTRAL = ["C3", "Cz", "C4", "FC1", "FC2", "CP1", "CP2"]


def make_recording(minutes=25.0, flow=(360, 600), sfreq=250, base_hr=70.0, hr_diff=10.0, theta_uv=4.0,
                   theta_hz=6.0, breath_rate=15.0, seed=0):
    """Returns an mne.io.RawArray. During `flow` (start, end seconds) the heart rate is
    base_hr + hr_diff and central channels get a theta_hz sine of amplitude theta_uv µV."""
    import mne
    import neurokit2 as nk
    total = int(round(minutes * 60))
    a, b = flow
    if not 0 <= a < b <= total:
        raise ValueError(f"flow period {a}-{b} s is outside the {total}-s recording")
    rng = np.random.default_rng(seed)
    n = total * sfreq
    t = np.arange(n) / sfreq

    src = mne.filter.filter_data(np.cumsum(rng.normal(size=(4, n)), axis=1), sfreq, 1, 40, verbose="error")
    src /= src.std(axis=1, keepdims=True)
    eeg = rng.uniform(-1, 1, size=(len(EEG_CHANNELS), 4)) @ src * 10 + rng.normal(size=(len(EEG_CHANNELS), n))
    in_flow = (t >= a) & (t < b)
    for ch in CENTRAL:
        eeg[EEG_CHANNELS.index(ch)] += in_flow * theta_uv * np.sin(2 * np.pi * theta_hz * t)

    pieces = [(0, a, base_hr), (a, b, base_hr + hr_diff), (b, total, base_hr)]
    ecg = np.concatenate([nk.ecg_simulate(duration=e - s, sampling_rate=sfreq, heart_rate=hr, random_state=seed + i)
                          for i, (s, e, hr) in enumerate(pieces) if e > s])[:n]
    rsp = nk.rsp_simulate(duration=total, sampling_rate=sfreq, respiratory_rate=breath_rate, random_state=seed)[:n]

    info = mne.create_info(EEG_CHANNELS + ["ECG", "RP"], sfreq, ["eeg"] * len(EEG_CHANNELS) + ["misc", "misc"])
    return mne.io.RawArray(np.vstack([eeg * 1e-6, ecg * 1e-3, rsp]), info, verbose="error")
