import numpy as np
import pytest
import pandas as pd

from flowml.baselines import TIME_FEATURES, cross_validated_predictions, time_baseline


def make_seg(n_subjects=10):
    """Made-up segment table: boredom always at 0, flow and frustration later."""
    rows = []
    for s in range(1, n_subjects + 1):
        flow_first = s % 2 == 0
        rows += [{"subject": s, "state": "boredom", "start_min": 0},
                 {"subject": s, "state": "flow", "start_min": 8 if flow_first else 16},
                 {"subject": s, "state": "frustration", "start_min": 16 if flow_first else 8}]
    return pd.DataFrame(rows)


def test_order_in_session_is_1_2_3():
    seg = make_seg(2)
    assert TIME_FEATURES["order_in_session"](seg).ravel().tolist() == [1, 3, 2, 1, 2, 3]


def test_one_prediction_per_segment():
    pred = time_baseline(make_seg(), "start_minute", n_splits=5)
    assert len(pred) == 30
    assert set(pred.columns) == {"subject", "y_true", "y_pred"}


def test_boredom_is_found_from_timing():
    pred = time_baseline(make_seg(), "start_minute", n_splits=5)
    bored = pred[pred["y_true"] == "boredom"]
    assert (bored["y_pred"] == "boredom").all()


def test_test_participant_never_in_training():
    """A model that memorises participants would score perfectly here; GroupKFold must stop it."""
    groups = np.repeat(np.arange(10), 3)
    X = groups.reshape(-1, 1).astype(float)        # feature = participant id (pure leakage bait)
    y = np.array(["a", "b", "c"] * 10)
    from sklearn.neighbors import KNeighborsClassifier
    y_pred = cross_validated_predictions(X, y, groups, n_splits=5, model=KNeighborsClassifier(1))
    assert (y_pred == y).mean() < 0.6


def test_normalize_within_subject_removes_person_offsets():
    from flowml.ml_features import normalize_within_subject
    feat = pd.DataFrame({"fold": 0, "subject": [1, 1, 1, 2, 2, 2], "x": [10., 11., 12., 100., 101., 102.]})
    z = normalize_within_subject(feat, ["x"])
    assert z["x"].tolist() == pytest.approx([-1, 0, 1, -1, 0, 1])


def test_flow_label_is_binary():
    from flowml.ml_features import add_flow_label
    out = add_flow_label(pd.DataFrame({"state": ["boredom", "flow", "frustration"]}))
    assert out["target"].tolist() == ["non-flow", "flow", "non-flow"]


def test_undersampling_balances_each_participant_and_is_same_in_every_fold():
    from flowml.ml_features import undersample_nonflow
    rows = [{"fold": f, "subject": s, "state": st, "chunk": c,
             "target": "flow" if st == "flow" else "non-flow"}
            for f in range(2) for s in (1, 2) for st in ("boredom", "flow", "frustration") for c in range(8)]
    out = undersample_nonflow(pd.DataFrame(rows), seed=0)
    counts = out[out["fold"] == 0].groupby(["subject", "target"]).size()
    assert (counts == 8).all()                                     # 8 flow + 8 non-flow per person
    k0 = out[out["fold"] == 0][["subject", "state", "chunk"]].values.tolist()
    k1 = out[out["fold"] == 1][["subject", "state", "chunk"]].values.tolist()
    assert sorted(k0) == sorted(k1)                                # same chunks in every fold
