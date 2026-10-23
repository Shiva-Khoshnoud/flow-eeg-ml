import numpy as np
import pytest

from flowml.microstates import backfit, segment_parameters, spatial_corr

RNG = np.random.default_rng(0)
MAPS = RNG.normal(size=(3, 16))
MAPS -= MAPS.mean(axis=1, keepdims=True)


def signal(sequence, noise=0.01):
    """EEG built from a known map sequence (polarity flipped at random, as in real data)."""
    X = np.stack([MAPS[m] * RNG.choice([-1, 1]) * 5 for m in sequence], axis=1)
    return X + RNG.normal(0, noise, X.shape)


def test_spatial_corr_ignores_polarity():
    assert spatial_corr(MAPS[:1], -MAPS[:1])[0, 0] == pytest.approx(1)


def test_known_sequence_is_recovered():
    seq = [0] * 10 + [1] * 10 + [2] * 10
    labels, _ = backfit(signal(seq), MAPS, min_corr=0.5, reject_up_to=4)
    assert labels.tolist() == seq


def test_low_correlation_gets_no_label():
    X = signal([0] * 10)
    X[:, 4] = RNG.normal(size=16)          # one sample that matches no map well
    X[:, 4] -= X[:, 4].mean()
    labels, corr = backfit(X, MAPS, min_corr=0.99, reject_up_to=0)
    assert labels[4] == -1


def test_short_run_is_absorbed_by_neighbours():
    seq = [0] * 10 + [1] * 2 + [0] * 10    # a 2-sample blip of map 1
    labels, _ = backfit(signal(seq), MAPS, min_corr=0.5, reject_up_to=4)
    assert (labels == 0).all()


def test_parameters_from_known_sequence():
    seq = [0] * 10 + [1] * 20 + [0] * 10 + [2] * 10      # 50 samples at 10 Hz = 5 s
    X = signal(seq)
    labels, corr = backfit(X, MAPS, min_corr=0.5, reject_up_to=4)
    p = segment_parameters(labels, corr, X, 3, sfreq=10)
    assert p[1]["coverage"] == pytest.approx(0.4)
    assert p[1]["mean_duration_s"] == pytest.approx(2.0)      # one inner run of 20 samples
    assert p[1]["occurrence_per_s"] == pytest.approx(1 / 5)
    assert p[0]["occurrence_per_s"] == pytest.approx(1 / 5)   # first run touches the edge -> not counted
    assert sum(v["gev"] for v in p.values()) == pytest.approx(1, abs=0.01)


def test_name_like_paper_recovers_letters_and_polarity():
    from flowml.cartool_io import name_like_paper
    rng = np.random.default_rng(1)
    paper = {"boredom": rng.normal(size=(6, 32))}
    paper["flow"] = paper["boredom"] + rng.normal(0, .2, (6, 32))
    paper["frustration"] = paper["boredom"] + rng.normal(0, .2, (6, 32))
    order = [3, 0, 5, 1, 4, 2]
    shuffled = paper["boredom"][order] * np.array([1, -1, 1, -1, 1, 1])[:, None]
    named, r = name_like_paper(shuffled, paper)
    assert np.allclose(named, paper["boredom"])           # letters and polarity restored
    assert np.allclose(r["boredom"], 1)
