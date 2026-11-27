"""Flow vs frustration (boredom removed from the study; Shiva, 2026-10-13).

Only the flow and frustration segments are used (8 + 8 chunks of 30 s per participant, so the
classes are balanced without undersampling). Every feature is z-scored within participant on
these flow + frustration chunks only. Same participants (43) and the same 5 participant folds.

Feature sets: time only (chunk minute + segment order), physio (6 ECG + 3 respiration),
physio + time, EEG microstates (24), physio + EEG.
Models: logistic regression (C tuned in inner CV) and random forest.
Order check: flow came before frustration in 27 participants and after it in 16. A model that
only uses time can be right for one group at most, so balanced accuracy is also reported
separately for each group.
Permutation test (logistic regression, 200 shuffles): within each participant the two labels
are swapped with probability 0.5.

Note: the microstate features come from ml_features_python.parquet, whose fold-wise maps were
built from the training participants' boredom, flow and frustration EEG (no labels of test
participants are used).

    python scripts/flow_vs_frustration.py
"""
import warnings

import numpy as np
import pandas as pd

from flowml.classify import run_chunk_cv
from flowml.config import PROJECT_ROOT, load_config
from flowml.ml_features import add_flow_label, microstate_columns, normalize_within_subject
from flowml.physio import PHYSIO_FEATURES
from flowml.segments import load_segments

warnings.filterwarnings("ignore")
STATES = ["flow", "frustration"]
TIME = ["minute", "order"]
N_PERM = 200


def per_group_bacc(pred, flow_first):
    """Mean per-participant balanced accuracy, separately for flow-first and flow-second people."""
    def bacc(g):
        rec = [(g.loc[g.target == c, "y_pred"] == c).mean() for c in ("flow", "non-flow")]
        return np.mean(rec)
    s = pred.groupby("subject").apply(bacc)
    return s[s.index.map(flow_first)].mean(), s[~s.index.map(flow_first)].mean()


def main():
    cfg = load_config()
    seed = cfg["cv"]["seed"]
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    eeg = microstate_columns(list("ABCDEF"))

    seg = load_segments(cfg, with_eeg_only=True)
    seg = seg[seg["state"].isin(STATES)].copy()
    seg["order"] = seg.groupby("subject")["start_min"].rank()            # 1 = earlier, 2 = later
    flow_first = seg[seg.state == "flow"].set_index("subject")["order"].eq(1)
    print(f"flow before frustration: {flow_first.sum()} participants, after: {(~flow_first).sum()}")

    ms = pd.read_parquet(out / "ml_features_python.parquet")
    ph = pd.read_parquet(out / "physio_features.parquet")
    feat = (ms[ms["state"].isin(STATES)]
            .merge(ph[["subject", "state", "chunk"] + PHYSIO_FEATURES], on=["subject", "state", "chunk"])
            .merge(seg[["subject", "state", "start_min", "order"]], on=["subject", "state"]))
    feat["minute"] = feat["start_min"] + 0.5 * feat["chunk"]
    feat = add_flow_label(normalize_within_subject(feat, eeg + PHYSIO_FEATURES))   # non-flow = frustration
    print("chunks per class:", feat[feat.fold == 0].groupby("state").size().to_dict())

    sets = [("time only", TIME), ("physio", PHYSIO_FEATURES), ("physio + time", PHYSIO_FEATURES + TIME),
            ("EEG microstates", eeg), ("physio + EEG", PHYSIO_FEATURES + eeg)]
    rows = []
    for name, cols in sets:
        for kind in ["logreg", "rf"]:
            s, pred, auc = run_chunk_cv(feat, cols, kind, seed=seed)
            g1, g2 = per_group_bacc(pred, flow_first)
            pred.replace({"non-flow": "frustration"}).to_csv(
                out / f"fvf_predictions_{name.replace(' + ', '_').replace(' ', '_')}_{kind}.csv", index=False)
            rows.append({"features": name, "model": kind, "chunk_bacc": s["bacc_mean"], "sd": s["bacc_sd"],
                         "auc": auc, "bacc_flow_first": g1, "bacc_flow_second": g2, "n": s["n_subjects"]})
            print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "fvf_results.csv", index=False)
    print(res.round(3).to_string(index=False))

    raw = ph[ph["state"].isin(STATES)].groupby(["subject", "state"])[PHYSIO_FEATURES].mean()
    diff = raw.xs("flow", level="state") - raw.xs("frustration", level="state")
    paired = pd.DataFrame({"flow_mean": raw.xs("flow", level="state").mean(),
                           "frustration_mean": raw.xs("frustration", level="state").mean(),
                           "mean_diff": diff.mean(), "n_flow_lower": (diff < 0).sum()})
    paired.to_csv(out / "fvf_physio_by_state.csv")
    print(paired.round(2))

    rng, perm = np.random.default_rng(seed + 1), []
    subjects = feat["subject"].unique()
    for name, cols in [("physio", PHYSIO_FEATURES), ("EEG microstates", eeg), ("physio + EEG", PHYSIO_FEATURES + eeg)]:
        obs = res[(res.features == name) & (res.model == "logreg")]["chunk_bacc"].item()
        null = []
        for _ in range(N_PERM):
            swap = dict(zip(subjects, rng.random(len(subjects)) < 0.5))
            f2 = feat.copy()
            sw = f2["subject"].map(swap).to_numpy()
            f2.loc[sw, "target"] = np.where(f2.loc[sw, "target"] == "flow", "non-flow", "flow")
            null.append(run_chunk_cv(f2, cols, "logreg", seed=seed)[0]["bacc_mean"])
        null = np.array(null)
        perm.append({"features": name, "model": "logreg", "observed": obs, "null_mean": null.mean(),
                     "null_95th": np.percentile(null, 95), "p": (1 + (null >= obs).sum()) / (1 + N_PERM)})
        print(perm[-1], flush=True)
    pd.DataFrame(perm).to_csv(out / "fvf_permutation.csv", index=False)


if __name__ == "__main__":
    main()
