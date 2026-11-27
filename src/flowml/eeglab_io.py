"""Recordings that exist only as EEGLAB exports (participants 36, 43, 44; 2026-11-26).

For these participants there is no BrainVision file. The original study exported the session as
  EEG:        G_<id>_2.set / .fdt         31 EEG channels, 250 Hz (microvolts)
  ECG:        G<id>2ECG.mat, variable ECG  250 Hz, microvolts
  breathing:  G<id>2RP.mat,  variable RP   250 Hz, millivolts
with exactly the same number of samples. For sub-01 and sub-02, where both exist, these files equal
the BrainVision recording downsampled to 250 Hz (r = 1.0000 in 0-0.05, 0.05-1 and 1-40 Hz, same
amplitude, no time offset). combine_eeglab_physio() joins the three into one recording with the
BrainVision channel names and units (volts), so the rest of the pipeline can read it unchanged.
"""
from pathlib import Path

import mne
import numpy as np
import scipy.io as sio

ECG_TO_VOLT = 1e-6   # .mat ECG is in microvolts
RP_TO_VOLT = 1e-3    # .mat RP is in millivolts (the unit of the RP channel in the BrainVision header)


def _mat_signal(path, variable):
    m = sio.loadmat(path, squeeze_me=True)
    if variable not in m:
        raise ValueError(f"{Path(path).name}: no variable '{variable}' (found {[k for k in m if not k.startswith('__')]})")
    return np.asarray(m[variable], dtype=float).ravel()


def combine_eeglab_physio(eeg, ecg, rp):
    """eeg: mne Raw (EEG channels, volts); ecg, rp: 1-D arrays in the .mat units (µV, mV), same length
    and sampling rate as eeg. Returns a new Raw with the EEG channels + 'ECG' (ecg) + 'RP' (misc),
    in volts, without annotations (the study's segment times come from IntervalOnsets.xlsx)."""
    n = eeg.n_times
    if len(ecg) != n or len(rp) != n:
        raise ValueError(f"lengths differ: EEG {n}, ECG {len(ecg)}, RP {len(rp)} samples")
    eeg = eeg.copy().pick("eeg").load_data(verbose="error")
    data = np.vstack([eeg.get_data(), ecg * ECG_TO_VOLT, rp * RP_TO_VOLT])
    info = mne.create_info(eeg.ch_names + ["ECG", "RP"], eeg.info["sfreq"],
                           ["eeg"] * len(eeg.ch_names) + ["ecg", "misc"])
    return mne.io.RawArray(data, info, verbose="error")


def read_eeglab_with_physio(set_path, ecg_mat, rp_mat):
    """Read the three exported files of one participant and combine them."""
    eeg = mne.io.read_raw_eeglab(set_path, preload=True, verbose="error")
    return combine_eeglab_physio(eeg, _mat_signal(ecg_mat, "ECG"), _mat_signal(rp_mat, "RP"))
