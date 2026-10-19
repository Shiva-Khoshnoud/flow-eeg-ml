"""Training vs validation loss per fold for the EEGNet flow vs frustration run
(data/processed/eegnet_history.csv).
    python scripts/plot_eegnet_history.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from flowml.config import PROJECT_ROOT

h = pd.read_csv(PROJECT_ROOT / "data/processed/eegnet_history.csv")
folds = sorted(h["fold"].unique())
fig, axes = plt.subplots(1, len(folds), figsize=(3.2 * len(folds), 3.2), sharey=True)
for ax, f in zip(axes, folds):
    d = h[h["fold"] == f]
    ax.axhline(0.693, color="#8a8984", lw=1, ls="--")
    ax.plot(d["epoch"], d["train_loss"], color="#2a78d6", lw=2, label="training participants")
    ax.plot(d["epoch"], d["val_loss"], color="#eb6834", lw=2, label="validation participants")
    best = d.loc[d["val_loss"].idxmin()]
    ax.plot(best["epoch"], best["val_loss"], "o", ms=8, color="#eb6834", mec="white", mew=2)
    ax.set_title(f"Fold {f} (best epoch {int(best['epoch'])})", fontsize=10)
    ax.set_xlabel("epoch")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e5e0", lw=0.8)
axes[0].set_ylabel("loss (cross-entropy)")
axes[0].text(1, 0.70, "chance 0.693", fontsize=8, color="#5f5e5a", va="bottom")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(PROJECT_ROOT / "reports/eegnet_loss_curves.png", dpi=150)
