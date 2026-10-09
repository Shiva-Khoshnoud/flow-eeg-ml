"""Fold-wise microstate features for classification (no leakage).

For every outer fold, map templates are built from the TRAINING subjects only
(their individual maps -> per-condition group maps -> combined maps), and then every chunk of
every subject is described with those templates:
  * shared-map features: GEV, mean duration, occurrence, coverage of the 6 combined maps (24)
  * fit-quality features: total GEV of each condition's map set (3) -- "which condition's
    maps describe this chunk best". Built from training labels only.
Test subjects never contribute to any template.
"""
import numpy as np
import pandas as pd

from flowml.microstates import backfit, group_maps, match_to_reference, segment_parameters
from flowml.replication import CONDITIONS


def chunk_iter(segment_raws, chunk_s):
    """Yield (state, chunk index, data array) for consecutive non-overlapping chunks."""
    for state, raw in segment_raws.items():
        X = raw.get_data()
        n = int(chunk_s * raw.info["sfreq"])
        for c in range(X.shape[1] // n):
            yield state, c, X[:, c * n:(c + 1) * n]


def fold_templates(indiv, train_subjects, info, fcfg, reference, seed):
    """Combined + per-condition maps from training subjects, named like the reference maps."""
    comb, per = group_maps(indiv, list(train_subjects), info, fcfg, seed)
    comb, r = match_to_reference(comb, reference)
    per = {c: match_to_reference(per[c], comb)[0] for c in CONDITIONS}
    return comb, per, float(r.min())


def chunk_features(X, comb, per, names, fcfg, sfreq):
    lab, corr = backfit(X, comb, fcfg["min_corr"], fcfg["reject_segments_up_to"])
    p = segment_parameters(lab, corr, X, len(names), sfreq)
    row = {f"{n}_{k}": v for i, n in enumerate(names) for k, v in p[i].items()}
    for c in CONDITIONS:
        lab_c, corr_c = backfit(X, per[c], fcfg["min_corr"], fcfg["reject_segments_up_to"])
        pc = segment_parameters(lab_c, corr_c, X, len(names), sfreq)
        row[f"fit_{c}"] = sum(v["gev"] for v in pc.values())
    return row


MICROSTATE_PARAMS = ["gev", "mean_duration_s", "occurrence_per_s", "coverage"]


def microstate_columns(names):
    """The 24 shared-map features: 4 parameters x 6 maps."""
    return [f"{n}_{k}" for n in names for k in MICROSTATE_PARAMS]


def normalize_within_subject(feat, columns, by=("fold", "subject")):
    """z-score every feature across all chunks of the same participant (per fold, because the
    templates and therefore the feature values differ per fold). Uses no labels; a test
    participant is normalised only with their own data. Constant features become 0."""
    out = feat.copy()
    g = out.groupby(list(by))[columns]
    mean, sd = g.transform("mean"), g.transform("std")
    out[columns] = ((out[columns] - mean) / sd.where(sd > 0)).fillna(0.0)
    return out


def add_flow_label(feat):
    """Binary target: 'flow' vs 'non-flow' (boredom + frustration)."""
    out = feat.copy()
    out["target"] = np.where(out["state"] == "flow", "flow", "non-flow")
    return out


def undersample_nonflow(feat, seed, target_col="target", positive="flow"):
    """Per participant: keep all flow chunks and a random selection of the same number of
    non-flow chunks (boredom and frustration chunks pooled). The same chunks are kept in every
    fold (selection by subject/state/chunk), so folds stay comparable."""
    rng = np.random.default_rng(seed)
    keys = feat[["subject", "state", "chunk", target_col]].drop_duplicates()
    keep = []
    for subject, g in keys.groupby("subject"):
        pos = g[g[target_col] == positive]
        neg = g[g[target_col] != positive]
        take = neg.iloc[rng.choice(len(neg), size=min(len(pos), len(neg)), replace=False)]
        keep.append(pd.concat([pos, take]))
    keep = pd.concat(keep)[["subject", "state", "chunk"]]
    return feat.merge(keep, on=["subject", "state", "chunk"], how="inner")
