"""Re-run the statistics of Khoshnoud, Alvarez Igarzábal & Wittmann (2026, Brain Topography 39:93)
on the Python pipeline, to check whether the published microstate effects still hold.

Paper procedure (Methods): group maps of each condition are fitted back to that condition's EEG
(4-min segment, whole segment); |r| < 0.5 -> no label; runs < 4 samples removed. Parameters per map:
GEV, mean duration, time coverage, occurrence. One-way repeated-measures ANOVA per map and parameter
(Greenhouse-Geisser), threshold p < 0.001, Bonferroni-corrected post-hoc tests. Transitions to/from
E and C: 3 (condition) x 5 (map pair) repeated-measures ANOVA.
"""
import numpy as np
import pandas as pd
import pingouin as pg

from flowml.microstates import _runs, backfit, segment_parameters

CONDITIONS = ["boredom", "flow", "frustration"]
PARAM_UNITS = {"gev": ("GEV (%)", 100), "mean_duration_s": ("Mean duration (ms)", 1000),
               "coverage": ("Time coverage (%)", 100), "occurrence_per_s": ("Occurrence (Hz)", 1)}


def transition_probabilities(labels, n_maps):
    """Cartool-style: P(i -> j) = transitions i->j / all transitions starting at i.
    Unlabelled samples are skipped; consecutive runs of the same map are merged."""
    starts, _ = _runs(labels)
    seq = [m for m in labels[starts] if m >= 0]
    seq = [m for i, m in enumerate(seq) if i == 0 or m != seq[i - 1]]
    counts = np.zeros((n_maps, n_maps))
    for a, b in zip(seq[:-1], seq[1:]):
        counts[a, b] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nan_to_num(counts / counts.sum(axis=1, keepdims=True))


def subject_measures(segment_raws, maps_by_condition, names, fcfg):
    """Parameters for one subject: one row per condition x map, plus transition matrices."""
    rows, trans = [], {}
    for cond, raw in segment_raws.items():
        X = raw.get_data()
        maps = maps_by_condition[cond]
        labels, corr = backfit(X, maps, fcfg["min_corr"], fcfg["reject_segments_up_to"])
        params = segment_parameters(labels, corr, X, len(names), raw.info["sfreq"])
        for i, name in enumerate(names):
            rows.append({"condition": cond, "map": name, **params[i],
                         "unlabelled": float((labels < 0).mean())})
        trans[cond] = transition_probabilities(labels, len(names))
    return rows, trans


def anova_table(df, names):
    """One-way RM ANOVA (GG-corrected) per parameter x map, with Bonferroni post-hocs."""
    out = []
    for param, (label, scale) in PARAM_UNITS.items():
        for name in names:
            d = df[df["map"] == name].copy()
            d["y"] = d[param] * scale
            a = pg.rm_anova(d, dv="y", within="condition", subject="subject", correction=True,
                            detailed=True, effsize="np2")
            row0 = a.iloc[0]
            # as in the paper: Greenhouse-Geisser correction only when sphericity is violated
            corrected = not bool(row0["sphericity"])
            p = row0["p_GG_corr"] if corrected else row0["p_unc"]
            eps = row0["eps"] if corrected else 1.0
            means = d.groupby("condition")["y"].agg(["mean", "std"])
            ph = pg.pairwise_tests(d, dv="y", within="condition", subject="subject", padjust="bonf")
            phd = {f"{r.A}-{r.B}": r["p_corr"] for _, r in ph.iterrows()}
            out.append({
                "parameter": label, "map": name,
                **{f"{c}": f"{means.loc[c, 'mean']:.2f} ({means.loc[c, 'std']:.2f})" for c in CONDITIONS},
                "F": round(float(row0["F"]), 2), "df": f"{2 * eps:.2f}, {2 * eps * (d.subject.nunique() - 1):.2f}",
                "p": float(p), "np2": round(float(row0["np2"]), 2),
                "p_flow_vs_boredom": phd.get("boredom-flow"), "p_flow_vs_frustration": phd.get("flow-frustration"),
                "p_boredom_vs_frustration": phd.get("boredom-frustration"),
                **{f"mean_{c}": means.loc[c, "mean"] for c in CONDITIONS},
            })
    return pd.DataFrame(out)


def transition_anova(trans, names, target, direction):
    """3 x 5 RM ANOVA on transitions to (direction='to') or from ('from') one target map."""
    t = names.index(target)
    rows = []
    for subj, by_cond in trans.items():
        for cond, M in by_cond.items():
            for j, other in enumerate(names):
                if j == t:
                    continue
                val = M[j, t] if direction == "to" else M[t, j]
                pair = f"{other}to{target}" if direction == "to" else f"{target}to{other}"
                rows.append({"subject": subj, "condition": cond, "pair": pair, "p": val})
    d = pd.DataFrame(rows)
    a = pg.rm_anova(d, dv="p", within=["condition", "pair"], subject="subject", effsize="np2")
    return d, a
