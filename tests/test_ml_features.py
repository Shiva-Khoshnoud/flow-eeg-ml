import pandas as pd
import pytest

from flowml.ml_features import add_flow_label, normalize_within_subject


def test_normalize_within_subject_removes_person_offsets():
    feat = pd.DataFrame({"fold": 0, "subject": [1, 1, 1, 2, 2, 2], "x": [10., 11., 12., 100., 101., 102.]})
    z = normalize_within_subject(feat, ["x"])
    assert z["x"].tolist() == pytest.approx([-1, 0, 1, -1, 0, 1])


def test_flow_label_is_binary():
    out = add_flow_label(pd.DataFrame({"state": ["flow", "frustration"]}))
    assert out["target"].tolist() == ["flow", "non-flow"]
