"""Which features drive the within-person flow vs frustration classifiers? (SHAP, 2026-10-14)

Per participant: StandardScaler + logistic regression (C = 0.1) fitted on all 6 blocks (same
model as scripts/within_person.py); SHAP values with shap.LinearExplainer on those blocks.
Per feature:
  importance     mean |SHAP|, averaged over participants (with SEM)
  n_toward_flow  participants in whom a higher value pushes toward flow (sign test vs 20/40)
Outputs: data/processed/within_person_shap{tag}.csv,
reports/within_person_shap{tag}.png        A: importance of the top 15; B: direction, all features
reports/within_person_shap_top5{tag}.png   the 5 most important features, highest first
reports/within_person_shap_beeswarm_flow_frustration{tag}.png
                                           SHAP value of every block of every participant for the
                                           10 most important features, most important on top;
                                           colour = feature value, z-scored within participant

Main analysis (2026-10-14): temporal EEG features left out by default (possible muscle activity);
outputs carry the suffix _notemporal.

    python scripts/within_person_shap.py                       # main: without temporal features
    python scripts/within_person_shap.py --exclude-regions     # check: all features
"""
import argparse
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from flowml.config import PROJECT_ROOT, load_config
from flowml.physio import PHYSIO_FEATURES
from flowml.spectral import feature_names

warnings.filterwarnings("ignore")
BLUE, GREY = "#2a78d6", "#8a8984"


def person_shap(d, cols):
    """SHAP values, mean |SHAP| and model weights of one participant; label 1 = flow."""
    d = d[d["period"].isin(["flow", "frustration"])]
    X = StandardScaler().fit_transform(d[cols].to_numpy(float))
    y = (d["period"] == "flow").astype(int).to_numpy()
    m = LogisticRegression(C=0.1, max_iter=1000).fit(X, y)
    sv = shap.LinearExplainer(m, X).shap_values(X)
    return sv, np.abs(sv).mean(axis=0), m.coef_[0], X


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="x", color="#e6e5e0", lw=0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude-regions", nargs="*", default=["temporal"],
                    help="EEG regions to leave out (default: temporal; give the flag with no value to keep all)")
    args = ap.parse_args()
    cols = [c for c in PHYSIO_FEATURES + feature_names() if not any(c.endswith("_" + r) for r in args.exclude_regions)]
    tag = "".join(f"_no{r}" for r in args.exclude_regions)
    cfg = load_config()
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    rep = PROJECT_ROOT / "reports"
    blocks = pd.read_parquet(out / "within_person_blocks.parquet")
    svs, imps, ws, xs = [], [], [], []
    for _, d in blocks.groupby("subject"):
        sv, imp, w, X = person_shap(d, cols)
        svs.append(sv); imps.append(imp); ws.append(w); xs.append(X)
    imps, n = np.array(imps), len(imps)
    res = pd.DataFrame({"feature": cols, "importance": imps.mean(0),
                        "importance_sem": imps.std(0, ddof=1) / np.sqrt(n),
                        "n_toward_flow": (np.array(ws) > 0).sum(axis=0)})
    res["p_toward_flow"] = [binomtest(int(k), n).pvalue for k in res.n_toward_flow]
    res = res.sort_values("importance", ascending=False).reset_index(drop=True)
    res.to_csv(out / f"within_person_shap{tag}.csv", index=False)
    print(f"n = {n} participants, {len(cols)} features")
    pd.set_option("display.width", 220)
    print(res.round(3).head(15).to_string(index=False))

    # A: importance (top 15, highest on top); B: direction (all features)
    top = res.head(15).iloc[::-1]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 7))
    y = np.arange(len(top))
    ax.barh(y, top.importance, 0.6, xerr=top.importance_sem, color=BLUE, error_kw={"ecolor": "#5f5e5a", "lw": 1})
    ax.set_yticks(y, top.feature)
    ax.set_xlabel(f"mean |SHAP| across {n} participants (error bar = SEM)")
    ax.set_title("A. Importance: top 15 features", fontsize=10, loc="left")
    d = res.sort_values("n_toward_flow")
    y2 = np.arange(len(d))
    sig = (d["p_toward_flow"] < 0.05).to_numpy()
    ax2.scatter(d.n_toward_flow[~sig], y2[~sig], s=36, color=GREY, zorder=3)
    ax2.scatter(d.n_toward_flow[sig], y2[sig], s=48, color=BLUE, zorder=3, label="p < 0.05 (sign test, uncorrected)")
    ax2.axvline(n / 2, color="#5f5e5a", lw=1)
    ax2.set_yticks(y2, d.feature, fontsize=7)
    ax2.set_xlim(0, n)
    ax2.set_xlabel(f"participants (of {n}) in whom a higher value pushes toward FLOW")
    ax2.set_title("B. Direction in the flow vs frustration models", fontsize=10, loc="left")
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    style(ax); style(ax2)
    fig.tight_layout()
    fig.savefig(rep / f"within_person_shap{tag}.png", dpi=150)
    plt.close(fig)

    # top 5, highest on top
    t5 = res.head(5).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    y = np.arange(5)
    ax.barh(y, t5.importance, 0.6, xerr=t5.importance_sem, color=BLUE, error_kw={"ecolor": "#5f5e5a", "lw": 1})
    ax.set_yticks(y, t5.feature)
    ax.set_xlabel(f"mean |SHAP| across {n} participants (error bar = SEM)")
    ax.set_title("Top 5 features: flow vs frustration", fontsize=11, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(rep / f"within_person_shap_top5{tag}.png", dpi=150)
    plt.close(fig)

    # beeswarm, 10 most important on top
    plt.figure()
    shap.summary_plot(np.vstack(svs), pd.DataFrame(np.vstack(xs), columns=cols), max_display=10, show=False,
                      plot_size=(8, 5.5), color_bar_label="feature value (z-scored within participant)")
    plt.title("Flow vs frustration (positive SHAP = toward FLOW)", fontsize=11, loc="left")
    plt.xlabel("SHAP value (impact on the classifier output)")
    plt.tight_layout()
    plt.savefig(rep / f"within_person_shap_beeswarm_flow_frustration{tag}.png", dpi=150)
    plt.close("all")


if __name__ == "__main__":
    main()
