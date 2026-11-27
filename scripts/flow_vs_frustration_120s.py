"""Flow vs frustration on 120-s windows (2 per state per participant), with a paired evaluation
(Step 1 of the 'improve accuracy' plan; Shiva, 2026-10-13).

Windows: each 4-min segment is split into 0-120 s and 120-240 s -> 2 flow + 2 frustration
windows per participant (43 participants, same 5 participant folds as before).
Features (all z-scored within participant on these 4 windows; no labels used):
  physio (9): computed directly on each 120-s window (data/processed/physio_features_120s.parquet;
              LF/HF on the window itself)
  EEG microstates (24): the fold-wise 30-s chunk parameters combined into 120 s
              (GEV, coverage, occurrence = mean of the 4 chunks; mean duration = coverage / occurrence)
  EEG spectral (22) and EEG complexity (10): src/flowml/spectral.py, computed on each 120-s window
              (data/processed/eeg_spectral_120s.parquet; added 2026-10-13, feature list fixed in advance)
  time (2): window start minute, segment order (reference only)
Models: logistic regression (C tuned in inner CV) and random forest.
Scores for held-out participants:
  window_bacc  balanced accuracy over the 4 windows, averaged across participants
  paired_acc   'which of the two segments is flow?': correct if the mean p(flow) of the flow
               windows is higher than that of the frustration windows (tie = 0.5). Chance = 0.5.
  both scores are also split by order (flow before / after frustration: 27 / 16 people).
  paired_balanced  mean of the paired accuracy in the two order groups. A model that only tracks
               time in session scores exactly 0.5 here (right for one group, wrong for the other),
               so this is the main score: it can't be inflated by the 27/16 order imbalance.
Permutation test (logistic regression, 200 shuffles): flow/frustration labels swapped within a
random half of the participants (their order group flips with the labels, 2026-11-27);
p-values for window_bacc, paired_acc and paired_balanced.
Note: only p_paired_balanced is protected against the time-in-session confound.

    python scripts/flow_vs_frustration_120s.py
"""
import warnings

import numpy as np
import pandas as pd

from flowml.classify import run_chunk_cv
from flowml.config import PROJECT_ROOT, load_config
from flowml.ml_features import MICROSTATE_PARAMS, add_flow_label, microstate_columns, normalize_within_subject
from flowml.physio import PHYSIO_FEATURES
from flowml.segments import load_segments
from flowml.spectral import feature_names as spectral_names

warnings.filterwarnings("ignore")
STATES = ["flow", "frustration"]
TIME = ["minute", "order"]
WIN_CHUNKS = 4          # 4 x 30 s = 120 s
N_PERM = 200


def microstates_120s(ms, letters="ABCDEF"):
    """Combine 30-s chunk microstate parameters into 120-s windows (per fold)."""
    ms = ms.assign(window=ms["chunk"] // WIN_CHUNKS)
    keys = ["fold", "is_test", "subject", "state", "window"]
    agg = ms.groupby(keys)[[f"{m}_{p}" for m in letters for p in ("gev", "coverage", "occurrence_per_s")]].mean()
    for m in letters:
        agg[f"{m}_mean_duration_s"] = agg[f"{m}_coverage"] / agg[f"{m}_occurrence_per_s"]
    return agg.reset_index()


def scores(pred, flow_first):
    """Per-participant window balanced accuracy and paired accuracy."""
    rows = []
    for s, g in pred.groupby("subject"):
        rec = [(g.loc[g.target == c, "y_pred"] == c).mean() for c in ("flow", "non-flow")]
        pf, pn = g.loc[g.target == "flow", "p_flow"].mean(), g.loc[g.target == "non-flow", "p_flow"].mean()
        rows.append({"subject": s, "window_bacc": np.mean(rec), "paired": 1.0 if pf > pn else (0.5 if pf == pn else 0.0),
                     "flow_first": flow_first[s]})
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    seed = cfg["cv"]["seed"]
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    eeg = microstate_columns(list("ABCDEF"))

    seg = load_segments(cfg, with_eeg_only=True)
    seg = seg[seg["state"].isin(STATES)].copy()
    seg["order"] = seg.groupby("subject")["start_min"].rank()
    flow_first = seg[seg.state == "flow"].set_index("subject")["order"].eq(1).to_dict()

    ms = microstates_120s(pd.read_parquet(out / "ml_features_python.parquet").query("state in @STATES"))
    ph = (pd.read_parquet(out / "physio_features_120s.parquet").rename(columns={"chunk": "window"})
          .query("state in @STATES"))
    feat = (ms.merge(ph[["subject", "state", "window"] + PHYSIO_FEATURES], on=["subject", "state", "window"])
              .merge(seg[["subject", "state", "start_min", "order"]], on=["subject", "state"]))
    sp_all = spectral_names()
    spec = [c for c in sp_all if not c.startswith(("pe_", "lzc_"))]
    cplx = [c for c in sp_all if c.startswith(("pe_", "lzc_"))]
    sp = pd.read_parquet(out / "eeg_spectral_120s.parquet").query("state in @STATES")
    feat = feat.merge(sp[["subject", "state", "window"] + sp_all], on=["subject", "state", "window"])
    feat["minute"] = feat["start_min"] + 2 * feat["window"]
    feat = add_flow_label(normalize_within_subject(feat, eeg + PHYSIO_FEATURES + sp_all))
    print("windows per participant:", feat[feat.fold == 0].groupby("subject").size().value_counts().to_dict(),
          "| participants:", feat.subject.nunique())

    sets = [("time only", TIME), ("physio", PHYSIO_FEATURES), ("EEG microstates", eeg),
            ("physio + EEG", PHYSIO_FEATURES + eeg), ("EEG spectral", spec), ("EEG complexity", cplx),
            ("EEG spectral + complexity", sp_all), ("physio + EEG spectral + complexity", PHYSIO_FEATURES + sp_all)]
    rows = []
    for name, cols in sets:
        for kind in ["logreg", "rf"]:
            _, pred, auc = run_chunk_cv(feat, cols, kind, seed=seed)
            sc = scores(pred, flow_first)
            ff = sc[sc.flow_first]; fs = sc[~sc.flow_first]
            rows.append({"features": name, "model": kind, "window_bacc": sc.window_bacc.mean(), "auc": auc,
                         "paired_acc": sc.paired.mean(), "paired_n_correct": sc.paired.sum(),
                         "paired_balanced": (ff.paired.mean() + fs.paired.mean()) / 2,
                         "paired_flow_first": ff.paired.mean(), "paired_flow_second": fs.paired.mean(),
                         "window_bacc_flow_first": ff.window_bacc.mean(), "window_bacc_flow_second": fs.window_bacc.mean()})
            pred.replace({"non-flow": "frustration"}).to_csv(
                out / f"fvf120_predictions_{name.replace(' + ', '_').replace(' ', '_')}_{kind}.csv", index=False)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "fvf120_results.csv", index=False)
    print(res.round(3).to_string(index=False))

    rng, perm = np.random.default_rng(seed + 1), []
    subjects = feat["subject"].unique()
    for name, cols in sets[1:]:
        obs = res[(res.features == name) & (res.model == "logreg")].iloc[0]
        nb, npair, nbal = [], [], []
        for _ in range(N_PERM):
            swap = dict(zip(subjects, rng.random(len(subjects)) < 0.5))
            f2 = feat.copy()
            sw = f2["subject"].map(swap).to_numpy()
            f2.loc[sw, "target"] = np.where(f2.loc[sw, "target"] == "flow", "non-flow", "flow")
            # a swapped participant's (new) flow label now sits on the other segment, so its order flips too;
            # otherwise the null paired_balanced would group people differently from the observed one
            ff_perm = {s: (not ff) if swap[s] else ff for s, ff in flow_first.items()}
            sc = scores(run_chunk_cv(f2, cols, "logreg", seed=seed)[1], ff_perm)
            nb.append(sc.window_bacc.mean()); npair.append(sc.paired.mean())
            nbal.append((sc[sc.flow_first].paired.mean() + sc[~sc.flow_first].paired.mean()) / 2)
        nb, npair, nbal = np.array(nb), np.array(npair), np.array(nbal)
        perm.append({"features": name, "model": "logreg",
                     "window_bacc": obs.window_bacc, "p_window_bacc": (1 + (nb >= obs.window_bacc).sum()) / (1 + N_PERM),
                     "paired_acc": obs.paired_acc, "p_paired": (1 + (npair >= obs.paired_acc).sum()) / (1 + N_PERM),
                     "null_paired_95th": np.percentile(npair, 95),
                     "paired_balanced": obs.paired_balanced,
                     "p_paired_balanced": (1 + (nbal >= obs.paired_balanced).sum()) / (1 + N_PERM),
                     "null_balanced_95th": np.percentile(nbal, 95)})
        print(perm[-1], flush=True)
    pd.DataFrame(perm).to_csv(out / "fvf120_permutation.csv", index=False)


if __name__ == "__main__":
    main()
