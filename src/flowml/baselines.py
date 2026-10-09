"""Non-EEG baselines. Any EEG model must beat these, not just chance.

Because boredom is always the first segment of the session, *when* a segment happened
already says a lot about its label. These models use only timing, never EEG.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

TIME_FEATURES = {
    "start_minute": lambda seg: seg[["start_min"]].to_numpy(float),
    # 1st, 2nd or 3rd segment of this participant's session
    "order_in_session": lambda seg: seg.groupby("subject")["start_min"].rank().to_frame().to_numpy(float),
}


def cross_validated_predictions(X, y, groups, n_splits, model=None):
    """Predict every row from a model that never saw that row's participant (GroupKFold).
    Returns an array of predicted labels, one per row."""
    model = model or LogisticRegression(max_iter=1000)
    y_pred = np.empty(len(y), dtype=object)
    for train, test in GroupKFold(n_splits=n_splits).split(X, y, groups):
        model.fit(X[train], y[train])
        y_pred[test] = model.predict(X[test])
    return y_pred


def time_baseline(seg, feature, n_splits, states=None):
    """Run one timing-only baseline. Returns a prediction table (subject, y_true, y_pred)
    that evaluate.summary() can score. states: keep only these states (e.g. flow vs frustration)."""
    if states:
        seg = seg[seg["state"].isin(states)].reset_index(drop=True)
    X = TIME_FEATURES[feature](seg)
    y = seg["state"].to_numpy()
    y_pred = cross_validated_predictions(X, y, seg["subject"].to_numpy(), n_splits)
    return pd.DataFrame({"subject": seg["subject"], "y_true": y, "y_pred": y_pred})
