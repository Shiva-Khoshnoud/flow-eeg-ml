import neurokit2 as nk
import numpy as np
import pytest

from flowml.synthetic import EEG_CHANNELS, make_recording


def test_synthetic_recording_layout_and_built_in_difference():
    raw = make_recording(minutes=3, flow=(30, 90), seed=1)
    assert raw.ch_names == EEG_CHANNELS + ["ECG", "RP"] and raw.info["sfreq"] == 250
    assert raw.times[-1] == pytest.approx(180, abs=0.01)
    ecg = raw.get_data(picks="ECG")[0]
    _, info = nk.ecg_peaks(nk.ecg_clean(ecg, sampling_rate=250), sampling_rate=250)
    beats = np.asarray(info["ECG_R_Peaks"]) / 250
    hr = lambda a, b: 60 / np.diff(beats[(beats >= a) & (beats < b)]).mean()
    assert hr(35, 85) - hr(105, 175) == pytest.approx(10, abs=3)                # +10 bpm in flow
    cz = raw.get_data(picks="Cz")[0]
    assert cz[30 * 250:90 * 250].std() > cz[100 * 250:160 * 250].std()            # extra theta in flow


def test_synthetic_rejects_period_outside_recording():
    with pytest.raises(ValueError, match="outside"):
        make_recording(minutes=1, flow=(30, 90))
