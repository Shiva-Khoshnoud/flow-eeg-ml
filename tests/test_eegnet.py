import numpy as np
import torch

from flowml.eegnet import EEGNet, n_parameters, window_index


def test_eegnet_output_shape_and_size():
    m = EEGNet(n_channels=32, n_samples=512)
    out = m(torch.randn(5, 1, 32, 512))
    assert out.shape == (5, 2)
    assert 1500 < n_parameters(m) < 3000          # compact model, ~2k weights


def test_max_norm_constraint():
    m = EEGNet(n_channels=32, n_samples=512)
    with torch.no_grad():
        m.classify.weight.mul_(100)
    m.apply_max_norm()
    assert m.classify.weight.norm(dim=1).max() <= 0.25 + 1e-6


def test_window_index_stays_inside_chunks():
    idx = window_index(n_chunks=2, chunk_len=3840, win=512, step=256)
    assert len(idx) == 2 * 14 and idx[:, 1].max() + 512 <= 3840
    idx = window_index(n_chunks=1, chunk_len=3840, win=512, step=512)
    assert len(idx) == 7
