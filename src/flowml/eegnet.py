"""EEGNet (Lawhern et al., 2018, J. Neural Eng. 15:056013) for flow vs non-flow on raw EEG.

Data preparation (no labels used, nothing shared between participants):
  clean recording -> EEG channels -> three 4-min segments -> resample to 128 Hz
  -> z-score every channel on all of the participant's own data -> 30-s chunks
  (numbered exactly like the microstate chunks, so the same undersampled chunks can be used).
Windows: 4 s, cut inside each chunk (2-s steps for training, no overlap for validation/test).
Training (inside each outer fold): 20% of the training participants are held out for early
stopping on validation loss; the weights of the best validation epoch are kept.
Scoring: window probabilities averaged per 30-s chunk, then the usual per-participant metrics.
"""
import time

import mne
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from flowml.config import PROJECT_ROOT
from flowml.evaluate import summary
from flowml.segments import cut_segments


# ---------------------------------------------------------------- model
class EEGNet(nn.Module):
    """EEGNet-F1,D. Input (batch, 1, channels, samples). Output: class logits."""

    def __init__(self, n_channels=32, n_samples=512, n_classes=2, F1=8, D=2, F2=16,
                 kern_len=64, dropout=0.25):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kern_len), padding="same", bias=False),       # temporal filters
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),    # spatial filters
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding="same", groups=F1 * D, bias=False),  # per map
            nn.Conv2d(F1 * D, F2, 1, bias=False),                                         # mix maps
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )
        self.classify = nn.Linear(F2 * (n_samples // 32), n_classes)
        self.spatial = self.block1[2]

    def forward(self, x):
        return self.classify(self.block2(self.block1(x)).flatten(1))

    def apply_max_norm(self):
        """Weight constraints from the paper: spatial filters norm <= 1, output layer <= 0.25."""
        with torch.no_grad():
            for w, c in ((self.spatial.weight, 1.0), (self.classify.weight, 0.25)):
                flat = w.view(w.shape[0], -1)
                norm = flat.norm(dim=1, keepdim=True).clamp(min=c)
                flat.mul_(c / norm)


def n_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------- data
def load_subject_chunks(subject, seg, cfg):
    """All 30-s chunks of one participant: (array chunks x channels x samples, metadata)."""
    dl = cfg["dl"]
    f = PROJECT_ROOT / cfg["data"]["processed_dir"] / f"sub-{subject:02d}_clean_raw.fif"
    raw = mne.io.read_raw_fif(f, preload=True, verbose="error").pick("eeg")
    parts = cut_segments(raw, seg[seg["subject"] == subject])
    data = {s: r.resample(dl["resample_hz"], verbose="error").get_data() for s, r in parts.items()}
    allx = np.concatenate(list(data.values()), axis=1)
    mean, sd = allx.mean(axis=1, keepdims=True), allx.std(axis=1, keepdims=True)
    n = int(cfg["features"]["chunk_s"] * dl["resample_hz"])
    X, meta = [], []
    for state, x in data.items():
        x = (x - mean) / sd
        for c in range(x.shape[1] // n):
            X.append(x[:, c * n:(c + 1) * n].astype(np.float32))
            meta.append({"subject": subject, "state": state, "chunk": c})
    return np.stack(X), pd.DataFrame(meta)


def window_index(n_chunks, chunk_len, win, step):
    """(chunk, start sample) pairs for windows that lie fully inside each chunk."""
    starts = np.arange(0, chunk_len - win + 1, step)
    return np.array([(c, s) for c in range(n_chunks) for s in starts], dtype=int)


def gather(X, idx, win):
    return torch.from_numpy(np.stack([X[c, :, s:s + win] for c, s in idx])[:, None])


# ---------------------------------------------------------------- training
def _epoch_loss(model, X, y, idx, win, batch, loss_fn, opt=None, rng=None):
    train = opt is not None
    model.train(train)
    order = rng.permutation(len(idx)) if train else np.arange(len(idx))
    total = 0.0
    with torch.set_grad_enabled(train):
        for b in range(0, len(order), batch):
            ii = idx[order[b:b + batch]]
            xb, yb = gather(X, ii, win), torch.from_numpy(y[ii[:, 0]])
            loss = loss_fn(model(xb), yb)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
                model.apply_max_norm()
            total += loss.item() * len(ii)
    return total / len(idx)


def predict_windows(model, X, idx, win, batch=256):
    model.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(idx), batch):
            out.append(torch.softmax(model(gather(X, idx[b:b + batch], win)), 1)[:, 1].numpy())
    return np.concatenate(out)


def train_eegnet(Xtr, ytr, Xva, yva, cfg, seed, log=print):
    """Train with early stopping on validation loss; returns the best-validation model + history."""
    dl = cfg["dl"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    win = int(dl["window_s"] * dl["resample_hz"])
    tr_idx = window_index(len(Xtr), Xtr.shape[2], win, int(dl["train_step_s"] * dl["resample_hz"]))
    va_idx = window_index(len(Xva), Xva.shape[2], win, win)
    model = EEGNet(n_channels=Xtr.shape[1], n_samples=win, F1=dl["F1"], D=dl["D"], F2=dl["F2"],
                   kern_len=dl["kern_len"], dropout=dl["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=dl["lr"])
    loss_fn = nn.CrossEntropyLoss()
    best, best_state, best_epoch, hist, wait = np.inf, None, 0, [], 0
    for epoch in range(1, dl["max_epochs"] + 1):
        t = time.time()
        tl = _epoch_loss(model, Xtr, ytr, tr_idx, win, dl["batch_size"], loss_fn, opt, rng)
        vl = _epoch_loss(model, Xva, yva, va_idx, win, 512, loss_fn)
        hist.append({"epoch": epoch, "train_loss": tl, "val_loss": vl, "seconds": time.time() - t})
        if vl < best:
            best, best_epoch, wait = vl, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if epoch % 10 == 0 or epoch == 1:
            log(f"  epoch {epoch:3d} train {tl:.3f} val {vl:.3f} (best {best:.3f} @ {best_epoch}) "
                f"{hist[-1]['seconds']:.1f}s")
        if wait >= dl["patience"]:
            break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist), best_epoch


def run_eegnet_cv(chunks, meta, folds, cfg, seed=42, positive="flow", only_folds=None, log=print):
    """chunks/meta: the kept (undersampled) chunks of all participants; meta has target.
    folds: {fold: list of test subjects}. Returns summary, chunk predictions, AUC, fold table,
    histories, models."""
    dl = cfg["dl"]
    win = int(dl["window_s"] * dl["resample_hz"])
    y = (meta["target"].to_numpy() == positive).astype(np.int64)
    preds, rows, hists, models = [], [], [], {}
    for fold, test_subs in folds.items():
        if only_folds is not None and fold not in only_folds:
            continue
        t0 = time.time()
        is_test = meta["subject"].isin(test_subs).to_numpy()
        train_subs = np.array(sorted(meta.loc[~is_test, "subject"].unique()))
        rng = np.random.default_rng(seed + fold)
        val_subs = rng.choice(train_subs, size=max(1, round(dl["val_fraction"] * len(train_subs))),
                              replace=False)
        is_val = meta["subject"].isin(val_subs).to_numpy()
        tr, va = ~is_test & ~is_val, is_val
        log(f"fold {fold}: {tr.sum()} train / {va.sum()} val / {is_test.sum()} test chunks")
        model, hist, best_epoch = train_eegnet(chunks[tr], y[tr], chunks[va], y[va], cfg, seed + fold, log)
        te_idx = window_index(is_test.sum(), chunks.shape[2], win, win)
        p_win = predict_windows(model, chunks[is_test], te_idx, win)
        m = meta[is_test].reset_index(drop=True).copy()
        m["p_flow"] = pd.Series(p_win).groupby(te_idx[:, 0]).mean().to_numpy()
        preds.append(m)
        hist["fold"] = fold
        hists.append(hist)
        models[fold] = model
        rows.append({"fold": fold, "best_epoch": best_epoch, "epochs_run": len(hist),
                     "best_val_loss": hist["val_loss"].min(), "val_subjects": ", ".join(map(str, val_subs)),
                     "minutes": (time.time() - t0) / 60})
        log(f"fold {fold} done: best epoch {best_epoch}/{len(hist)}, {rows[-1]['minutes']:.1f} min")
    p = pd.concat(preds)
    p["y_pred"] = np.where(p["p_flow"] > 0.5, positive, "non-flow")
    s = summary(p.rename(columns={"target": "y_true"}), labels=[positive, "non-flow"])
    auc = float(roc_auc_score(p["target"] == positive, p["p_flow"]))
    return s, p, auc, pd.DataFrame(rows), pd.concat(hists), models
