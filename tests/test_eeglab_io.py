"""Combining EEGLAB EEG with separate ECG / breathing exports (synthetic data only)."""
import mne
import numpy as np
import pytest

from flowml.eeglab_io import combine_eeglab_physio
from flowml.preprocess import find_recording


def _eeg(n=500, sfreq=250.0):
    info = mne.create_info(["Fp1", "Cz", "O2"], sfreq, "eeg")
    return mne.io.RawArray(np.random.default_rng(0).normal(0, 20e-6, (3, n)), info, verbose="error")


def test_combined_has_brainvision_names_types_and_volts():
    eeg = _eeg()
    ecg = np.full(eeg.n_times, 1000.0)     # µV
    rp = np.full(eeg.n_times, 200.0)       # mV
    raw = combine_eeglab_physio(eeg, ecg, rp)
    assert raw.ch_names == ["Fp1", "Cz", "O2", "ECG", "RP"]
    assert raw.get_channel_types() == ["eeg", "eeg", "eeg", "ecg", "misc"]
    assert raw.info["sfreq"] == 250
    np.testing.assert_allclose(raw.get_data(picks="eeg"), eeg.get_data())
    assert raw.get_data(picks="ECG")[0, 0] == pytest.approx(1e-3)      # 1000 µV = 1 mV
    assert raw.get_data(picks="RP")[0, 0] == pytest.approx(0.2)        # 200 mV = 0.2 V
    assert len(raw.annotations) == 0


def test_combined_refuses_different_lengths():
    eeg = _eeg()
    with pytest.raises(ValueError, match="lengths differ"):
        combine_eeglab_physio(eeg, np.zeros(eeg.n_times - 1), np.zeros(eeg.n_times))


def test_find_recording_prefers_vhdr_then_combined_fif(tmp_path):
    folder = tmp_path / "P36"
    folder.mkdir()
    (folder / "G_36_2_combined_raw.fif").write_bytes(b"")
    assert find_recording(tmp_path, 36).name == "G_36_2_combined_raw.fif"
    (folder / "G_36_2.vhdr").write_text("")
    assert find_recording(tmp_path, 36).name == "G_36_2.vhdr"
