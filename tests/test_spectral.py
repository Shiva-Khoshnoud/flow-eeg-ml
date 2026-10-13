import numpy as np

from flowml.spectral import REGIONS, feature_names, window_features


def test_alpha_rhythm_shows_up_as_alpha_power():
    rng = np.random.default_rng(0)
    chs = sorted({c for v in REGIONS.values() for c in v})
    sf, t = 250.0, np.arange(0, 20, 1 / 250.0)
    X = rng.normal(size=(len(chs), len(t))) * 1e-6
    X += 5e-6 * np.sin(2 * np.pi * 10 * t)            # 10 Hz on every channel
    f = window_features(X, chs, sf)
    assert list(f) == feature_names() and len(f) == 32
    assert f["relpow_alpha_occipital"] > f["relpow_theta_occipital"]
    assert f["relpow_alpha_occipital"] > f["relpow_beta_occipital"]
    assert 0 < f["pe_frontal"] <= 1
