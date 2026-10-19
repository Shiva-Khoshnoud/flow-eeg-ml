"""Cross-validated classification of flow vs frustration from window features (outer folds by
participant, inner GroupKFold for tuning the logistic regression)."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from flowml.evaluate import summary


def make_model(kind, seed, class_weight=None):
    if kind == "logreg":
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight=class_weight))
        return GridSearchCV(pipe, {"logisticregression__C": [0.01, 0.1, 1, 10]}, cv=GroupKFold(3),
                            scoring="balanced_accuracy")
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=seed, n_jobs=2,
                                  class_weight=class_weight)


def run_chunk_cv(feat, columns, kind, positive="flow", seed=42, class_weight=None):
    """feat needs columns target, subject, state, fold, is_test. Scored per window: balanced
    accuracy per participant, averaged, and AUC over all windows."""
    preds = []
    for fold in sorted(feat["fold"].unique()):
        d = feat[feat["fold"] == fold]
        tr, te = d[~d["is_test"]], d[d["is_test"]]
        model = make_model(kind, seed, class_weight=class_weight)
        fit_kw = {"groups": tr["subject"].to_numpy()} if kind == "logreg" else {}
        model.fit(tr[columns].to_numpy(), tr["target"].to_numpy(), **fit_kw)
        k = list(model.classes_).index(positive)
        p = te[["subject", "state", "target"]].copy()
        p["p_flow"] = model.predict_proba(te[columns].to_numpy())[:, k]
        preds.append(p)
    p = pd.concat(preds)
    p["y_pred"] = np.where(p["p_flow"] > 0.5, positive, "non-flow")
    s = summary(p.rename(columns={"target": "y_true"}), labels=[positive, "non-flow"])
    return s, p, float(roc_auc_score(p["target"] == positive, p["p_flow"]))
