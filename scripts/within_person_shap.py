"""Which features drive the within-person classifiers? SHAP for flow vs frustration and for the
two unlabelled gameplay periods (ctrl_a = earlier, ctrl_b = later), 2026-10-14.

Per participant: StandardScaler + logistic regression (C = 0.1) fitted on all 6 blocks of the
pair (same model as scripts/within_person.py); SHAP values with shap.LinearExplainer on those
blocks. Per feature and comparison:
  importance       mean |SHAP|, averaged over participants
  n_toward_earlier participants in whom a higher value pushes toward the EARLIER block
                   (for flow vs frustration: flow or frustration, whichever came first)
  n_toward_flow    (flow vs frustration only) participants in whom higher value pushes toward flow
Outputs: data/processed/within_person_shap.csv, reports/within_person_shap.png,
reports/within_person_shap_top5.png (top 5 features of each classification, highest first,
with the other classification's value for the same feature; mean |SHAP| +/- SEM),
reports/within_person_shap_beeswarm_flow_frustration.png and ..._unlabelled.png (SHAP value of
every block of every participant for the 10 most important features, most important on top;
colour = feature value, z-scored within participant)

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
from scipy.stats import binomtest, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from flowml.config import PROJECT_ROOT, load_config
from flowml.physio import PHYSIO_FEATURES
from flowml.spectral import feature_names

warnings.filterwarnings("ignore")
COLS = PHYSIO_FEATURES + feature_names()


def person_shap(d, first, second, cols=None):
    """Mean |SHAP| and model weight per feature; label 1 = `first`."""
    d = d[d["period"].isin([first, second])]
    X = StandardScaler().fit_transform(d[cols or COLS].to_numpy(float))
    y = (d["period"] == first).astype(int).to_numpy()
    m = LogisticRegression(C=0.1, max_iter=1000).fit(X, y)
    sv = shap.LinearExplainer(m, X).shap_values(X)
    return np.abs(sv).mean(axis=0), m.coef_[0], sv, X


def main():
    global COLS
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude-regions", nargs="*", default=["temporal"],
                    help="EEG regions to leave out (default: temporal; give the flag with no value to keep all)")
    args = ap.parse_args()
    COLS = [c for c in COLS if not any(c.endswith("_" + r) for r in args.exclude_regions)]
    tag = "".join(f"_no{r}" for r in args.exclude_regions)
    cfg = load_config()
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    blocks = pd.read_parquet(out / "within_person_blocks.parquet")
    imp_f, imp_c, w_f_flow, w_f_early, w_c_early = [], [], [], [], []
    sv_f, x_f, sv_c, x_c = [], [], [], []
    for s, d in blocks.groupby("subject"):
        st = d.groupby("period")["start_min"].first()
        flow_first = st["flow"] < st["frustration"]
        i, w, sv, X = person_shap(d, "flow", "frustration")      # positive weight -> toward flow
        sv_f.append(sv); x_f.append(X)
        imp_f.append(i); w_f_flow.append(w); w_f_early.append(w if flow_first else -w)
        i, w, sv, X = person_shap(d, "ctrl_a", "ctrl_b")         # positive weight -> toward earlier
        sv_c.append(sv); x_c.append(X)
        imp_c.append(i); w_c_early.append(w)
    n = len(imp_f)
    res = pd.DataFrame({
        "feature": COLS,
        "importance_flow_frustration": np.mean(imp_f, axis=0),
        "importance_control": np.mean(imp_c, axis=0),
        "n_toward_flow": (np.array(w_f_flow) > 0).sum(axis=0),
        "n_toward_earlier_flow_frustration": (np.array(w_f_early) > 0).sum(axis=0),
        "n_toward_earlier_control": (np.array(w_c_early) > 0).sum(axis=0),
    })
    for c in ["n_toward_flow", "n_toward_earlier_flow_frustration", "n_toward_earlier_control"]:
        res["p_" + c[2:]] = [binomtest(int(k), n).pvalue for k in res[c]]
    res = res.sort_values("importance_flow_frustration", ascending=False)
    res.to_csv(out / f"within_person_shap{tag}.csv", index=False)
    rho = spearmanr(res.importance_flow_frustration, res.importance_control)
    rho_dir = spearmanr(res.n_toward_earlier_flow_frustration, res.n_toward_earlier_control)
    print(f"n = {n} participants, {len(COLS)} features")
    print(f"importance ranking, flow-frustration vs control: Spearman rho = {rho.statistic:.2f} (p = {rho.pvalue:.3g})")
    print(f"'toward earlier block' counts, flow-frustration vs control: rho = {rho_dir.statistic:.2f} (p = {rho_dir.pvalue:.3g})")
    pd.set_option("display.width", 220)
    print(res.round(3).head(15).to_string(index=False))

    top = res.head(15).iloc[::-1]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 7), gridspec_kw={"width_ratios": [1, 1]})
    y = np.arange(len(top))
    ax.barh(y + 0.2, top.importance_flow_frustration, 0.38, color="#2a78d6", label="flow vs frustration")
    ax.barh(y - 0.2, top.importance_control, 0.38, color="#eb6834", label="two unlabelled periods")
    ax.set_yticks(y, top.feature)
    ax.set_xlabel("mean |SHAP| (average over participants)")
    ax.set_title("A. Importance: top 15 features", fontsize=10, loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    # B: direction in the flow vs frustration models
    d = res.sort_values("n_toward_flow")
    y2 = np.arange(len(d))
    sig = d["p_toward_flow"] < 0.05
    ax2.scatter(d.n_toward_flow[~sig], y2[~sig], s=36, color="#8a8984", zorder=3)
    ax2.scatter(d.n_toward_flow[sig], y2[sig], s=48, color="#2a78d6", zorder=3, label="p < 0.05 (sign test, uncorrected)")
    ax2.axvline(n / 2, color="#5f5e5a", lw=1)
    ax2.set_yticks(y2, d.feature, fontsize=7)
    ax2.set_xlim(0, n)
    ax2.set_xlabel(f"participants (of {n}) in whom a higher value pushes toward FLOW")
    ax2.set_title("B. Direction in the flow vs frustration models", fontsize=10, loc="left")
    ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    for a in (ax, ax2):
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.grid(axis="x", color="#e6e5e0", lw=0.8)
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "reports" / f"within_person_shap{tag}.png", dpi=150)
    plot_top5(np.array(imp_f), np.array(imp_c), PROJECT_ROOT / "reports" / f"within_person_shap_top5{tag}.png")
    for sv, X, name, title in [
            (sv_f, x_f, "flow_frustration", "Flow vs frustration (positive SHAP = toward FLOW)"),
            (sv_c, x_c, "unlabelled", "Two unlabelled periods (positive SHAP = toward the EARLIER period)")]:
        plot_beeswarm(np.vstack(sv), np.vstack(X), title,
                      PROJECT_ROOT / "reports" / f"within_person_shap_beeswarm_{name}{tag}.png")


def plot_beeswarm(sv, X, title, path, k=10):
    """SHAP summary (beeswarm) of the k most important features, most important on top."""
    plt.figure()
    shap.summary_plot(sv, pd.DataFrame(X, columns=COLS), max_display=k, show=False, plot_size=(8, 5.5),
                      color_bar_label="feature value (z-scored within participant)")
    plt.title(title, fontsize=11, loc="left")
    plt.xlabel("SHAP value (impact on the classifier output)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close("all")


def plot_top5(imp_f, imp_c, path, k=5):
    """Two panels: the k most important features of each classification, sorted from highest
    (top) to lowest; the other classification's value for the same feature is shown alongside."""
    n = len(imp_f)
    m = {"F": imp_f.mean(0), "U": imp_c.mean(0)}
    e = {"F": imp_f.std(0, ddof=1) / np.sqrt(n), "U": imp_c.std(0, ddof=1) / np.sqrt(n)}
    col = {"F": "#2a78d6", "U": "#eb6834"}
    name = {"F": "flow vs frustration", "U": "two unlabelled periods"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
    for ax, main, other in zip(axes, ("F", "U"), ("U", "F")):
        idx = list(np.argsort(-m[main])[:k])                   # highest first
        y = np.arange(k)[::-1]                                  # highest at the top
        ax.barh(y + 0.2, m[main][idx], 0.38, xerr=e[main][idx], color=col[main], label=name[main],
                error_kw={"ecolor": "#5f5e5a", "lw": 1})
        ax.barh(y - 0.2, m[other][idx], 0.38, xerr=e[other][idx], color=col[other], alpha=0.45,
                label=name[other] + " (same feature)", error_kw={"ecolor": "#5f5e5a", "lw": 1})
        ax.set_yticks(y, [COLS[i] for i in idx])
        ax.set_title(f"Top {k}: {name[main]}", fontsize=11, loc="left")
        ax.set_xlabel(f"mean |SHAP| across {n} participants (error bar = SEM)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="x", color="#e6e5e0", lw=0.8)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    main()
