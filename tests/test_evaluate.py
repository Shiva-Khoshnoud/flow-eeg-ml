import pandas as pd
import pytest

from flowml.evaluate import summary

TRUE = ["boredom", "flow", "frustration"] * 2


def make_preds(y_true, y_pred, subject=1):
    return pd.DataFrame({"subject": subject, "y_true": y_true, "y_pred": y_pred})


def test_perfect_prediction():
    s = summary(make_preds(TRUE, TRUE))
    assert s["bacc_mean"] == pytest.approx(1)


def test_always_predicting_flow_is_at_chance():
    s = summary(make_preds(TRUE, ["flow"] * 6))
    assert s["bacc_mean"] == pytest.approx(1 / 3)
    assert s["chance"] == pytest.approx(1 / 3)


def test_score_is_averaged_across_participants():
    preds = pd.concat([make_preds(TRUE, TRUE, subject=1),            # perfect: 1.0
                       make_preds(TRUE, ["flow"] * 6, subject=2)])   # chance: 0.33
    s = summary(preds)
    assert s["n_subjects"] == 2
    assert s["bacc_mean"] == pytest.approx((1 + 1 / 3) / 2)