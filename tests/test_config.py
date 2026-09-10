import pytest

from flowml.config import load_config


def test_default_config_loads():
    cfg = load_config()
    assert cfg["data"]["sfreq"] == 250
    assert cfg["data"]["n_channels"] == 32
    assert cfg["cv"]["n_splits"] >= 2


def test_missing_section_raises(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("data:\n  sfreq: 250\n")
    with pytest.raises(KeyError):
        load_config(bad)