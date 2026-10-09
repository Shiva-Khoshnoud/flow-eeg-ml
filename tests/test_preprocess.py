import mne
import numpy as np
import pandas as pd
import pytest

from flowml.preprocess import PreprocessError, crop_session, find_bad_channels, find_vhdr
from flowml.segments import cut_segments

PP = {"online_reference": "Fz", "flat_uv": 0.5, "bad_z": 8.0, "min_corr": 0.4}
# the 31 recorded channels + the Fz reference, as in the real recordings
CHANNELS = ["Fp1", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7", "TP9", "CP5", "CP1", "Pz",
            "P3", "P7", "O1", "Oz", "O2", "P4", "P8", "TP10", "CP6", "CP2", "Cz", "C4", "T8",
            "FT10", "FC6", "FC2", "F4", "F8", "Fp2", "Fz"]


def make_raw(minutes=1.0, sfreq=250, seed=0):
    """Fake EEG: every channel mixes the same 4 'brain sources' (similar strength everywhere)
    plus a little noise, so channels are correlated like real EEG. Fz is the flat reference."""
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 * sfreq)
    sources = np.cumsum(rng.normal(size=(4, n)), axis=1)
    sources -= sources.mean(axis=1, keepdims=True)
    sources = mne.filter.filter_data(sources, sfreq, 1, 40, verbose="error")
    sources /= sources.std(axis=1, keepdims=True)
    data = rng.uniform(-1, 1, size=(len(CHANNELS), 4)) @ sources * 10 + rng.normal(size=(len(CHANNELS), n))
    data[CHANNELS.index("Fz")] = 0
    info = mne.create_info(CHANNELS, sfreq, "eeg")
    return mne.io.RawArray(data * 1e-6, info, verbose="error")


def test_find_vhdr_ignores_folder_case(tmp_path):
    (tmp_path / "p33").mkdir()
    (tmp_path / "p33" / "G_0033_2.vhdr").write_text("x")
    assert find_vhdr(tmp_path, 33).name == "G_0033_2.vhdr"


def test_find_vhdr_missing_subject(tmp_path):
    with pytest.raises(PreprocessError, match="no folder"):
        find_vhdr(tmp_path, 36)


def test_crop_session_rejects_short_recording():
    with pytest.raises(PreprocessError, match="need 25"):
        crop_session(make_raw(minutes=1), session_minutes=25)


def test_clean_channels_are_not_bad():
    assert find_bad_channels(make_raw(), PP) == []


def test_flat_channel_is_found():
    raw = make_raw()
    raw._data[CHANNELS.index("P4")] = 0
    assert find_bad_channels(raw, PP) == ["P4"]


def test_noisy_channel_is_found():
    raw = make_raw()
    raw._data[CHANNELS.index("C3")] += np.random.default_rng(1).normal(0, 30e-6, raw.n_times)
    assert find_bad_channels(raw, PP) == ["C3"]


def test_loose_channel_is_found():
    raw = make_raw()
    # a signal unrelated to the brain sources, e.g. an electrode that lost contact
    raw._data[CHANNELS.index("O1")] = np.random.default_rng(2).normal(0, 1, raw.n_times).cumsum() * 1e-6
    raw._data[CHANNELS.index("O1")] = mne.filter.filter_data(raw._data[CHANNELS.index("O1")], 250, 1, 40,
                                                            verbose="error")
    assert find_bad_channels(raw, PP) == ["O1"]


def test_reference_channel_is_never_bad():
    assert "Fz" not in find_bad_channels(make_raw(), PP)


def test_cut_segments_gives_exact_four_minutes():
    raw = make_raw(minutes=12)
    seg = pd.DataFrame({"subject": 1, "state": ["boredom", "flow", "frustration"],
                        "start_min": [0, 4, 8], "end_min": [4, 8, 12]})
    parts = cut_segments(raw, seg)
    assert set(parts) == {"boredom", "flow", "frustration"}
    for p in parts.values():
        assert p.n_times == 4 * 60 * 250


def test_cut_segments_rejects_segment_after_recording():
    seg = pd.DataFrame({"subject": 1, "state": ["flow"], "start_min": [10], "end_min": [14]})
    with pytest.raises(Exception, match="recording ends"):
        cut_segments(make_raw(minutes=12), seg)


def test_extreme_window_is_marked_not_deleted():
    from flowml.preprocess import mark_bad_windows
    raw = make_raw(minutes=1)
    n_before = raw.n_times
    raw._data[CHANNELS.index("Fp1"), 2500:2600] = 500e-6         # 0.4-s burst at 10 s
    frac = mark_bad_windows(raw, {"max_abs_uv": 100.0})
    assert raw.n_times == n_before                              # nothing removed
    assert list(raw.annotations.description) == ["BAD_amplitude"]
    assert raw.annotations.onset[0] == pytest.approx(10.0)
    assert frac == pytest.approx(1 / 60)
