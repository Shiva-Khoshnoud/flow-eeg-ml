"""Calibrate-then-detect demo on the study data (src/flowml/detector.py, 2026-11-02).

For each participant, using the saved 10-s window features (scripts/within_person_10s.py):
  calibrate  on the first two 60-s blocks of flow and of frustration (12 + 12 windows = 2 min each,
             the minimum the detector accepts); the calibration quality check uses these blocks only
  detect     on the third block of each state (6 + 6 windows), which the detector has never seen
Scores per participant:
  paired_acc         mean p(flow) of the flow minute above that of the frustration minute?
  window_auc         ranking of the 12 single test windows
  label_acc_window   share of the 12 test windows labelled correctly from p_flow > 0.5
  label_acc_smooth   the same from the 60-s smoothed probability (the detector's label)
  label_acc_flow / label_acc_frustration   label_acc_smooth for each state separately
The first --register participants' detectors are saved in the MLflow model registry
(flow-detector-sub-XX, experiment 'flow-detector'), with their held-out scores.
Outputs: data/processed/detector_demo_windows.csv (every test window), detector_demo_scores.csv,
detector_demo_summary.csv; MLflow experiment 'flow-detector-demo' (--no-mlflow switches it off).

    python scripts/calibrate_detect_demo.py               # register 10 detectors
    python scripts/calibrate_detect_demo.py --register 0  # register none
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

from flowml.config import PROJECT_ROOT, load_config
from flowml.detector import MIN_WINDOWS_PER_STATE, SMOOTH_WINDOWS, calibrate, detect, model_name, save_detector
from flowml.tracking import track_run

warnings.filterwarnings("ignore")
CAL_BLOCKS, TEST_BLOCK = (0, 1), 2


def p_above(x):
    x = x - 0.5
    return wilcoxon(x, alternative="greater").pvalue if (x != 0).any() else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--register", type=int, default=10, help="register the detectors of the first N participants")
    ap.add_argument("--no-mlflow", action="store_true", help="no MLflow recording or registration")
    args = ap.parse_args()
    cfg = load_config()
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    win = pd.read_parquet(out / "within_person_windows.parquet").rename(columns={"period": "state"})
    subjects = sorted(win.subject.unique())
    to_register = set(subjects[:args.register]) if not args.no_mlflow else set()

    rows, wins = [], []
    for s in subjects:
        d = win[win.subject == s].sort_values(["state", "block", "window"])
        person = f"sub-{s:02d}"
        det = calibrate(d[d.block.isin(CAL_BLOCKS)], person)
        res = {st: detect(det, d[(d.state == st) & (d.block == TEST_BLOCK)]) for st in ("flow", "frustration")}
        p_f, p_r = res["flow"]["p_flow"], res["frustration"]["p_flow"]
        truth = np.r_[np.ones(len(p_f)), np.zeros(len(p_r))]
        p_all = np.r_[p_f, p_r]
        sm_all = np.r_[res["flow"]["p_flow_smooth"], res["frustration"]["p_flow_smooth"]]
        row = {"subject": s, **det.quality,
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
            with track_run("flow-detector", person, {"calibration_blocks": "0, 1", "test_block": TEST_BLOCK}) as run:
                save_detector(det, run, {f"heldout_{k}": row[k] for k in
                                         ("paired_acc", "window_auc", "label_acc_window", "label_acc_smooth")})
            print(f"{person}: registered as {model_name(person)}", flush=True)

    sc = pd.DataFrame(rows)
    wn = pd.concat(wins, ignore_index=True)
    sc.to_csv(out / "detector_demo_scores.csv", index=False)
    wn.to_csv(out / "detector_demo_windows.csv", index=False)
    rho = spearmanr(sc.cv_paired_acc, sc.window_auc)
    summ = {"n_participants": len(sc), "paired_acc": sc.paired_acc.mean(), "p_paired_vs_chance": p_above(sc.paired_acc),
            "n_paired_correct": int((sc.paired_acc == 1).sum()),
            "window_auc": sc.window_auc.mean(), "p_window_auc_vs_chance": p_above(sc.window_auc),
            "label_acc_window": sc.label_acc_window.mean(), "label_acc_smooth": sc.label_acc_smooth.mean(),
            "p_label_smooth_vs_chance": p_above(sc.label_acc_smooth),
            "label_acc_flow": sc.label_acc_flow.mean(), "label_acc_frustration": sc.label_acc_frustration.mean(),
            "calibration_cv_paired_acc": sc.cv_paired_acc.mean(),
            "rho_calibration_quality_vs_heldout_auc": rho.statistic, "p_rho": rho.pvalue}
    pd.DataFrame([summ]).to_csv(out / "detector_demo_summary.csv", index=False)

    pd.set_option("display.width", 200)
    ex = subjects[0]
    print(f"\nExample: detector output for sub-{ex:02d} on its unseen third minute of each state")
    print(wn[wn.subject == ex].round(3).to_string(index=False))
    print("\nSummary over participants")
    for k, v in summ.items():
        print(f"  {k:40s} {v:.3f}" if isinstance(v, float) else f"  {k:40s} {v}")

    params = {"calibration_blocks": "0, 1 (2 min per state)", "test_block": TEST_BLOCK,
              "min_windows_per_state": MIN_WINDOWS_PER_STATE, "smooth_windows": SMOOTH_WINDOWS,
              "model": "SimpleImputer(mean) + StandardScaler + LogisticRegression(C=0.1)",
              "registered": ", ".join(model_name(f"sub-{s:02d}") for s in sorted(to_register)) or "none"}
    with track_run("flow-detector-demo", "calibrate_2min_detect_1min", params, enabled=not args.no_mlflow) as run:
        run.log_metrics({k: v for k, v in summ.items()})
        run.log_files([out / "detector_demo_scores.csv", out / "detector_demo_windows.csv",
                       out / "detector_demo_summary.csv"])


if __name__ == "__main__":
    main()
