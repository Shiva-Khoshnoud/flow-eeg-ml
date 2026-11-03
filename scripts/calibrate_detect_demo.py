"""Calibrate-then-detect demo on the study data (src/flowml/detector.py, 2026-11-02).

For each participant, using the saved 10-s window features (scripts/within_person_10s.py):
  calibrate  on the first two 60-s blocks of flow and of frustration (12 + 12 windows = 2 min each,
             the minimum the detector accepts); the calibration quality check uses these blocks only
  detect     on the third block of each state (6 + 6 windows), which the detector has never seen
Scores per participant:
  paired_acc         mean p(flow) of the flow minute above that of the frustration minute?
  window_auc         ranking of the 12 single test windows
  label_acc_window   share of the 12 test windows labelled correctly from p_flow > 0.5
  label_acc_smooth   the same from the smoothed probability (the detector's label); the test minute has
                     only 6 windows, so window k is smoothed over the k + 1 windows seen so far (10-60 s)
  label_acc_flow / label_acc_frustration   label_acc_smooth for each state separately
Tests across participants (one-sided, vs chance):
  paired_acc         exact binomial test on the participants with a correct vs wrong ranking (ties left out)
  other scores       Wilcoxon signed-rank test vs 0.5 (participants at exactly 0.5 kept, Pratt method)
Calibration check vs held-out result (Spearman, like-for-like): calibration window AUC vs held-out
window AUC, and calibration paired accuracy vs held-out paired accuracy.
Participants whose data cannot give a detector (too few calibration windows, no test minute) are
skipped with a printed reason.
The first --register participants' detectors are saved in the MLflow model registry
(flow-detector-sub-XX, experiment 'flow-detector'), with their held-out scores, after all participants
have been scored. They are tagged purpose = demo (they are calibrated on 2 minutes only) and with a
demo_id that is also logged in the summary run, which links the registered versions to their run.
Outputs: data/processed/detector_demo_windows.csv (every test window), detector_demo_scores.csv,
detector_demo_summary.csv; MLflow experiment 'flow-detector-demo' (--no-mlflow switches it off).

    python scripts/calibrate_detect_demo.py               # register 10 detectors
    python scripts/calibrate_detect_demo.py --register 0  # register none
"""
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

from flowml.config import PROJECT_ROOT, load_config
from flowml.detector import (MIN_WINDOWS_PER_STATE, MODEL_DESCRIPTION, SMOOTH_WINDOWS, CalibrationError, calibrate,
                             detect, model_name, save_detector)
from flowml.tracking import track_run

CAL_BLOCKS, TEST_BLOCK = (0, 1), 2
HELDOUT_LOGGED = ("paired_acc", "window_auc", "label_acc_window", "label_acc_smooth")


def p_above(x):
    """Wilcoxon signed-rank test, one-sided, scores above 0.5; values at exactly 0.5 kept (Pratt)."""
    x = np.asarray(x) - 0.5
    return wilcoxon(x, alternative="greater", zero_method="pratt").pvalue if (x != 0).any() else 1.0


def p_binomial(paired):
    """Exact binomial test, one-sided: more correct (1) than wrong (0) rankings; ties (0.5) left out."""
    n_correct, n_wrong = int((paired == 1).sum()), int((paired == 0).sum())
    return binomtest(n_correct, n_correct + n_wrong, alternative="greater").pvalue if n_correct + n_wrong else 1.0


def rho(sc, a, b):
    """Spearman correlation between two score columns (NaN if a column is missing or constant)."""
    if a not in sc or b not in sc or sc[a].nunique() < 2 or sc[b].nunique() < 2:
        return np.nan, np.nan
    r = spearmanr(sc[a], sc[b])
    return float(r.statistic), float(r.pvalue)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", type=int, default=10, help="register the detectors of the first N participants")
    ap.add_argument("--no-mlflow", action="store_true", help="no MLflow recording or registration")
    args = ap.parse_args()
    if args.register < 0:
        ap.error("--register must be 0 or more")
    cfg = load_config()
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    win = pd.read_parquet(out / "within_person_windows.parquet").rename(columns={"period": "state"})
    subjects = sorted(win.subject.unique())
    to_register = set(subjects[:args.register]) if not args.no_mlflow else set()

    rows, wins, skipped, to_save = [], [], [], []
    for s in subjects:
        d = win[win.subject == s].sort_values(["state", "block", "window"])   # detect() needs time order
        person = f"sub-{s:02d}"
        test = {st: d[(d.state == st) & (d.block == TEST_BLOCK)] for st in ("flow", "frustration")}
        if any(t.empty for t in test.values()):
            skipped.append(s)
            print(f"{person}: skipped (no test block {TEST_BLOCK} for both states)", flush=True)
            continue
        try:
            det = calibrate(d[d.block.isin(CAL_BLOCKS)], person)
        except CalibrationError as e:
            skipped.append(s)
            print(f"{person}: skipped ({e})", flush=True)
            continue
        res = {st: detect(det, t) for st, t in test.items()}
        p_f, p_r = res["flow"]["p_flow"], res["frustration"]["p_flow"]
        truth = np.r_[np.ones(len(p_f)), np.zeros(len(p_r))]
        p_all = np.r_[p_f, p_r]
        sm_all = np.r_[res["flow"]["p_flow_smooth"], res["frustration"]["p_flow_smooth"]]
        row = {"subject": s, **(det.quality or {}),
               "paired_acc": 1.0 if p_f.mean() > p_r.mean() else 0.5 if p_f.mean() == p_r.mean() else 0.0,
               "window_auc": roc_auc_score(truth, p_all),
               "label_acc_window": float(((p_all > 0.5) == truth).mean()),
               "label_acc_smooth": float(((sm_all > 0.5) == truth).mean()),
               "label_acc_flow": float((res["flow"]["label"] == "flow").mean()),
               "label_acc_frustration": float((res["frustration"]["label"] == "frustration").mean()),
               "mean_p_flow_window": float(p_all.mean())}
        rows.append(row)
        for st, r in res.items():
            wins.append(r.assign(subject=s, true_state=st)[["subject", "true_state", "block", "window",
                                                            "p_flow", "p_flow_smooth", "label"]])
        if s in to_register:
            to_save.append((det, row))

    sc = pd.DataFrame(rows)
    wn = pd.concat(wins, ignore_index=True)
    sc.to_csv(out / "detector_demo_scores.csv", index=False)
    wn.to_csv(out / "detector_demo_windows.csv", index=False)
    rho_auc, p_rho_auc = rho(sc, "cv_window_auc", "window_auc")
    rho_paired, p_rho_paired = rho(sc, "cv_paired_acc", "paired_acc")
    summ = {"n_participants": len(sc), "n_skipped": len(skipped),
            "paired_acc": sc.paired_acc.mean(), "p_paired_vs_chance": p_binomial(sc.paired_acc),
            "n_paired_correct": int((sc.paired_acc == 1).sum()),
            "window_auc": sc.window_auc.mean(), "p_window_auc_vs_chance": p_above(sc.window_auc),
            "label_acc_window": sc.label_acc_window.mean(), "label_acc_smooth": sc.label_acc_smooth.mean(),
            "p_label_smooth_vs_chance": p_above(sc.label_acc_smooth),
            "label_acc_flow": sc.label_acc_flow.mean(), "label_acc_frustration": sc.label_acc_frustration.mean(),
            "calibration_cv_paired_acc": sc["cv_paired_acc"].mean() if "cv_paired_acc" in sc else np.nan,
            "calibration_cv_window_auc": sc["cv_window_auc"].mean() if "cv_window_auc" in sc else np.nan,
            "rho_cv_window_auc_vs_heldout_window_auc": rho_auc, "p_rho_window_auc": p_rho_auc,
            "rho_cv_paired_acc_vs_heldout_paired_acc": rho_paired, "p_rho_paired_acc": p_rho_paired}
    pd.DataFrame([summ]).to_csv(out / "detector_demo_summary.csv", index=False)

    pd.set_option("display.width", 200)
    ex = subjects[0]
    print(f"\nExample: detector output for sub-{ex:02d} on its unseen third minute of each state")
    print(wn[wn.subject == ex].round(3).to_string(index=False))
    print("\nSummary over participants")
    for k, v in summ.items():
        print(f"  {k:40s} {v:.3f}" if isinstance(v, float) else f"  {k:40s} {v}")

    # register only after every participant has been scored, so a crash leaves no partial set
    demo_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    cal_blocks = ", ".join(map(str, CAL_BLOCKS))
    for det, row in to_save:
        with track_run("flow-detector", det.person, {"calibration_blocks": cal_blocks, "test_block": TEST_BLOCK}) as run:
            save_detector(det, run, {f"heldout_{k}": row[k] for k in HELDOUT_LOGGED},
                          tags={"purpose": "demo", "demo_id": demo_id})
        print(f"{det.person}: registered as {model_name(det.person)} (purpose = demo)", flush=True)

    params = {"calibration_blocks": f"{cal_blocks} ({len(CAL_BLOCKS)} min per state)", "test_block": TEST_BLOCK,
              "min_windows_per_state": MIN_WINDOWS_PER_STATE, "smooth_windows": SMOOTH_WINDOWS,
              "model": MODEL_DESCRIPTION, "demo_id": demo_id,
              "registered": ", ".join(model_name(det.person) for det, _ in to_save) or "none"}
    with track_run("flow-detector-demo", "calibrate_2min_detect_1min", params, enabled=not args.no_mlflow) as run:
        run.log_metrics({k: v for k, v in summ.items()})
        run.log_files([out / "detector_demo_scores.csv", out / "detector_demo_windows.csv",
                       out / "detector_demo_summary.csv"])


if __name__ == "__main__":
    main()
