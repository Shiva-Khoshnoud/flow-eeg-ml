"""How well can the state be guessed from timing alone (no EEG)?

    python scripts/time_baseline.py

Prints a table and saves it to data/processed/time_baseline.csv.
"""
import pandas as pd

from flowml.baselines import TIME_FEATURES, time_baseline
from flowml.config import PROJECT_ROOT, load_config
from flowml.evaluate import STATES, summary
from flowml.segments import load_segments

TASKS = {"3-class": STATES, "flow vs frustration": ["flow", "frustration"]}


def main():
    cfg = load_config()
    seg = load_segments(cfg, with_eeg_only=True)
    rows = []
    for task, states in TASKS.items():
        for feature in TIME_FEATURES:
            pred = time_baseline(seg, feature, cfg["cv"]["n_splits"], states)
            s = summary(pred, labels=states)
            rows.append({"task": task, "feature": feature, **s})
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 120)
    print(out.round(3).to_string(index=False))
    out.to_csv(PROJECT_ROOT / cfg["data"]["processed_dir"] / "time_baseline.csv", index=False)


if __name__ == "__main__":
    main()
