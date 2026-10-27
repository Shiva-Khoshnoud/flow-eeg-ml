"""How stable is the direction of each feature in the per-person flow vs frustration models? (2026-10-22;
10-s windows the default since 2026-10-27)

Main (default): the 10-s window models of scripts/within_person_10s.py (36 windows, 32 features per
person). --blocks-60s: the earlier 60-s block models of scripts/within_person.py (6 blocks, 35 features).
Each person's model (StandardScaler + logistic regression, C = 0.1) is refitted on the 9 training sets of
the within-person cross-validation (all data except one flow block and one frustration block).
Per person and feature:
  sign_agreement  share of the 9 refits whose weight has the same sign as the fit on all data
  stable          all 9 refits agree with the full fit (sign_agreement = 1)
Reference: 5 random-noise features (standard normal per block or window) are added to every model and
treated like the real features, showing how stable a feature without information looks. With windows,
the noise varies freely between neighbouring windows, while real features drift slowly within a
segment; the reference is therefore a lower bound for an uninformative feature.
Outputs: data/processed/within_person_sign_stability{tag}.csv (per feature),
reports/within_person_sign_stability{tag}.png

    python scripts/within_person_sign_stability.py                                  # main: 10-s windows
    python scripts/within_person_sign_stability.py --blocks-60s                     # 60-s blocks
    python scripts/within_person_sign_stability.py --blocks-60s --exclude-regions   # 60-s, all features
"""
import argparse
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from flowml.config import PROJECT_ROOT, load_config
from flowml.physio import PHYSIO_FEATURES
from flowml.spectral import feature_names
from flowml.within_person import BLOCKS, WIN_PHYSIO

warnings.filterwarnings("ignore")
N_NOISE = 5


def weights(X, y):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)).fit(X, y)
    return m[-1].coef_[0]


def person_signs(d, cols, rng):
    """Full-fit sign (+1 = toward flow) and agreement of the 9 refits, per feature (+ noise).
    d: one participant's rows with columns period and block (one row per block, or six per block)."""
    d = d[d["period"].isin(["flow", "frustration"])].reset_index(drop=True)
    X = np.hstack([d[cols].to_numpy(float), rng.standard_normal((len(d), N_NOISE))])
    y = (d["period"] == "flow").to_numpy(int)
    blk = d["block"].to_numpy()
    full = np.sign(weights(X, y))
    agree = np.zeros(X.shape[1])
    for i in range(len(BLOCKS)):
        for j in range(len(BLOCKS)):
            keep = ~(((y == 1) & (blk == i)) | ((y == 0) & (blk == j)))
            agree += np.sign(weights(X[keep], y[keep])) == full
    return full, agree / len(BLOCKS) ** 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks-60s", action="store_true", help="use the 60-s block models instead")
    ap.add_argument("--exclude-regions", nargs="*", default=["temporal"],
                    help="with --blocks-60s: EEG regions to leave out (default: temporal; no value keeps all)")
    args = ap.parse_args()
    cfg = load_config()
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    if args.blocks_60s:
        cols = [c for c in PHYSIO_FEATURES + feature_names() if not any(c.endswith("_" + r) for r in args.exclude_regions)]
        tag = "".join(f"_no{r}" for r in args.exclude_regions)
        blocks = pd.read_parquet(out / "within_person_blocks.parquet")
    else:
        cols = WIN_PHYSIO + [c for c in feature_names() if not c.endswith("_temporal")]
        tag = "_10s"
        blocks = pd.read_parquet(out / "within_person_windows.parquet")
    rng = np.random.default_rng(0)
    names = cols + [f"noise_{k + 1}" for k in range(N_NOISE)]
    S, A = [], []
    for _, d in blocks.groupby("subject"):
        s, a = person_signs(d, cols, rng)
        S.append(s); A.append(a)
    S, A = np.array(S), np.array(A)
    n = len(S)
    stable = A == 1
    res = pd.DataFrame({
        "feature": names,
        "mean_sign_agreement": A.mean(0),
        "n_stable": stable.sum(0),
        "n_stable_toward_flow": (stable & (S > 0)).sum(0),
        "n_stable_toward_frustration": (stable & (S < 0)).sum(0),
        "n_toward_flow_full_fit": (S > 0).sum(0),
    })
    res["p_direction_among_stable"] = [binomtest(int(f), int(f + r)).pvalue if f + r else np.nan
                                       for f, r in zip(res.n_stable_toward_flow, res.n_stable_toward_frustration)]
    shap = pd.read_csv(out / f"within_person_shap{tag}.csv")[["feature", "importance"]]
    res = res.merge(shap, on="feature", how="left").sort_values("mean_sign_agreement", ascending=False)
    res.to_csv(out / f"within_person_sign_stability{tag}.csv", index=False)
    noise = res[res.feature.str.startswith("noise_")]
    real = res[~res.feature.str.startswith("noise_")]
    pd.set_option("display.width", 220)
    print(f"n = {n} participants, {len(cols)} features + {N_NOISE} noise features, 9 refits per person")
    print(f"noise features: mean sign agreement {noise.mean_sign_agreement.mean():.3f} "
          f"(range {noise.mean_sign_agreement.min():.3f}-{noise.mean_sign_agreement.max():.3f}), "
          f"stable in {noise.n_stable.mean():.1f} of {n} people on average (max {noise.n_stable.max()})")
    print(f"real features:  mean sign agreement {real.mean_sign_agreement.mean():.3f}, "
          f"stable in {real.n_stable.mean():.1f} of {n} people on average")
    print(res.round(3).to_string(index=False))
    plot(res, n, rng_ref=noise.n_stable.max(), path=PROJECT_ROOT / "reports" / f"within_person_sign_stability{tag}.png")


def plot(res, n, rng_ref, path):
    """Per feature: people whose sign is stable in all 9 refits, split by direction."""
    d = res[~res.feature.str.startswith("noise_")].copy()
    d["order"] = d.n_stable_toward_flow - d.n_stable_toward_frustration
    d = d.sort_values(["order", "n_stable"])
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(8, 8.5))
    ax.barh(y, d.n_stable_toward_flow, 0.7, color="#2a78d6", label="stable, higher value → flow")
    ax.barh(y, -d.n_stable_toward_frustration, 0.7, color="#eb6834", label="stable, higher value → frustration")
    ax.axvline(0, color="#5f5e5a", lw=1)
    ax.set_yticks(y, d.feature, fontsize=8)
    lim = max(d.n_stable_toward_flow.max(), d.n_stable_toward_frustration.max()) + 2
    ax.set_xlim(-lim, lim)
    ax.set_xticks(ax.get_xticks(), [str(abs(int(t))) for t in ax.get_xticks()])
    ax.set_xlabel(f"participants (of {n}) whose sign is the same in all 9 refits\n"
                  f"(random-noise features: at most {rng_ref} people)")
    ax.set_title("Direction of each feature, counting only people with a stable sign", fontsize=11, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="x", color="#e6e5e0", lw=0.8)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
