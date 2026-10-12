"""Random forest with nested hyperparameter tuning and SHAP-based feature selection.

Everything that learns from data happens inside each outer training fold:
  1. grid search (inner GroupKFold by participant) over 5 random-forest hyperparameters
  2. fit the tuned forest on all training features, rank features by mean |SHAP| (flow class)
  3. keep the top-k features, refit the tuned forest on them, predict the held-out participants
Test participants never influence tuning, ranking or selection.
"""
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold

from flowml.evaluate import summary

RF_GRID = {
    "n_estimators": [200, 500],          # number of trees
    "max_depth": [None, 5, 10],          # how deep each tree may grow
    "min_samples_leaf": [1, 5, 20],      # minimum chunks in a leaf
    "max_features": ["sqrt", 0.5],       # features tried at each split
    "max_samples": [0.5, None],          # share of the data each tree is trained on
}


def shap_ranking(model, X, columns, positive_index, max_rows=400, seed=0):
    """Mean |SHAP value| per feature for the positive class (on up to max_rows training rows)."""
    rng = np.random.default_rng(seed)
    if len(X) > max_rows:
        X = X[rng.choice(len(X), max_rows, replace=False)]
    sv = shap.TreeExplainer(model).shap_values(X, check_additivity=False)
    sv = sv[positive_index] if isinstance(sv, list) else sv[..., positive_index]
    return pd.Series(np.abs(sv).mean(axis=0), index=columns).sort_values(ascending=False)


def run_rf_shap_cv(feat, columns, k, positive="flow", seed=42, inner_splits=3, n_jobs=2):
    """Nested CV on chunk features (needs columns target, subject, state, fold, is_test).
    Returns (summary, predictions, AUC, per-fold table of best params and selected features)."""
    preds, folds = [], []
    for fold in sorted(feat["fold"].unique()):
        d = feat[feat["fold"] == fold]
        tr, te = d[~d["is_test"]], d[d["is_test"]]
        X, y, g = tr[columns].to_numpy(), tr["target"].to_numpy(), tr["subject"].to_numpy()
        search = GridSearchCV(RandomForestClassifier(random_state=seed), RF_GRID, cv=GroupKFold(inner_splits),
                              scoring="balanced_accuracy", n_jobs=n_jobs)
        search.fit(X, y, groups=g)
        best = search.best_estimator_
        pos = list(best.classes_).index(positive)
        ranking = shap_ranking(best, X, columns, pos, seed=seed)
        keep = list(ranking.index[:k])
        final = RandomForestClassifier(random_state=seed, **search.best_params_).fit(tr[keep].to_numpy(), y)
        p = te[["subject", "state", "target"]].copy()
        p["p_flow"] = final.predict_proba(te[keep].to_numpy())[:, list(final.classes_).index(positive)]
        preds.append(p)
        folds.append({"fold": fold, "inner_bacc": search.best_score_, **search.best_params_,
                      "selected": ", ".join(keep), **{f"shap_{c}": ranking[c] for c in columns}})
    p = pd.concat(preds)
    p["y_pred"] = np.where(p["p_flow"] > 0.5, positive, "non-flow")
    s = summary(p.rename(columns={"target": "y_true"}), labels=[positive, "non-flow"])
    return s, p, float(roc_auc_score(p["target"] == positive, p["p_flow"])), pd.DataFrame(folds)
