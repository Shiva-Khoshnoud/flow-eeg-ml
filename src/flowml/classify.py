"""Cross-validated classification of states from chunk features (outer GroupKFold by subject,
inner GroupKFold for tuning). Chunk probabilities are averaged per segment, so each held-out
participant gets one prediction per segment."""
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


def run_binary_cv(feat, columns, kind, positive="flow", seed=42, class_weight="balanced"):
    """Flow vs non-flow. feat needs columns 'target', 'subject', 'state', 'fold', 'is_test'.
    Returns (segment summary, chunk summary, segment predictions, AUC over segments)."""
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
    seg = p.groupby(["subject", "state", "target"], as_index=False)["p_flow"].mean()
    seg["y_pred"] = np.where(seg["p_flow"] > 0.5, positive, "non-flow")
    labels = [positive, "non-flow"]
    seg_sum = summary(seg.rename(columns={"target": "y_true"}), labels=labels)
    p["y_pred"] = np.where(p["p_flow"] > 0.5, positive, "non-flow")
    chunk_sum = summary(p.rename(columns={"target": "y_true"}), labels=labels)
    auc = roc_auc_score(seg["target"] == positive, seg["p_flow"])
    return seg_sum, chunk_sum, seg, float(auc)


def run_cv(feat, columns, states, kind, seed=42, label_col="state"):
    """feat: rows from ml_features (one per subject x chunk x fold, with 'fold' and 'is_test')."""
    feat = feat[feat["state"].isin(states)]
    preds = []
    for fold in sorted(feat["fold"].unique()):
        d = feat[feat["fold"] == fold]
        tr, te = d[~d["is_test"]], d[d["is_test"]]
        model = make_model(kind, seed)
        fit_kw = {"groups": tr["subject"].to_numpy()} if kind == "logreg" else {}
        model.fit(tr[columns].to_numpy(), tr[label_col].to_numpy(), **fit_kw)
        proba = model.predict_proba(te[columns].to_numpy())
        p = pd.DataFrame(proba, columns=model.classes_, index=te.index)
        p[["subject", "state"]] = te[["subject", label_col]]
        preds.append(p)
    p = pd.concat(preds)
    seg = p.groupby(["subject", "state"])[list(states)].mean()
    out = pd.DataFrame({"subject": seg.index.get_level_values(0), "y_true": seg.index.get_level_values(1),
                        "y_pred": seg.idxmax(axis=1).to_numpy()})
    chunk = pd.DataFrame({"subject": p["subject"], "y_true": p["state"], "y_pred": p[list(states)].idxmax(axis=1)})
    return summary(out, labels=states), summary(chunk, labels=states), out


def run_chunk_cv(feat, columns, kind, positive="flow", seed=42, class_weight=None):
    """Like run_binary_cv but scored per chunk (balanced accuracy per participant, averaged)
    and AUC over all chunks. Used for the undersampled dataset, where a participant's kept
    non-flow chunks come from two different segments."""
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
