import numpy as np

from flowml.physio import clean_rr, lf_hf, time_domain


def test_clean_rr_rejects_implausible_intervals():
    peaks = np.cumsum([0, 1000, 1000, 1000, 150, 1000, 1000, 1000])   # 1000 Hz, one extra beat
    rr, t, ok = clean_rr(peaks, 1000)
    assert not ok[3] and ok[[0, 1, 2]].all()


def test_time_domain_constant_rhythm():
    rr = np.full(30, 1.0)
    d = time_domain(rr, np.ones(30, bool))
    assert abs(d["hr_mean"] - 60) < 1e-9 and d["rmssd"] == 0 and d["pnn50"] == 0


def test_lf_hf_finds_respiratory_band():
    t = np.cumsum(np.full(150, 0.8))                       # 120 s of beats
    rr = 0.8 + 0.03 * np.sin(2 * np.pi * 0.25 * t)         # 0.25 Hz modulation = HF band
    d = lf_hf(rr, t, np.ones(len(t), bool), 0, 120)
    assert d["ln_hf"] > d["ln_lf"] + 2
