"""How we score state predictions: within each held-out participant, then averaged."""
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

STATES = ["boredom", "flow", "frustration"]


def per_subject_scores(pred_df):
    """One row per participant. pred_df needs columns: subject, y_true, y_pred."""
    rows = []
    for subj, g in pred_df.groupby("subject"):
        rows.append({
            "subject": subj,
            "n_chunks": len(g),
            "bacc": balanced_accuracy_score(g["y_true"], g["y_pred"]),
        })
    return pd.DataFrame(rows)


def summary(pred_df, labels=STATES):
    """The numbers we report: average across participants, next to chance."""
    s = per_subject_scores(pred_df)
    return {
        "bacc_mean": float(s["bacc"].mean()),
        "bacc_sd": float(s["bacc"].std()),
        "chance": 1 / len(labels),
        "n_subjects": int(len(s)),
    }