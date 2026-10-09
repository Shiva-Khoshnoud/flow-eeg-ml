"""Check whether the published microstate effects (Brain Topography 2026) hold in this pipeline.

    python scripts/replicate_paper.py

Two versions:
  per_condition : paper procedure - each condition's group maps fitted to that condition's EEG
  common        : the combined maps fitted to all conditions (what the ML model uses)
Writes data/processed/replication_<version>_anova.csv and _transitions.txt.
"""
import pickle

import mne
import numpy as np
import pandas as pd

from flowml.config import PROJECT_ROOT, load_config
from flowml.microstates import load_segment_raws
from flowml.replication import CONDITIONS, anova_table, subject_measures, transition_anova
from flowml.segments import load_segments


def main():
    mne.set_log_level("ERROR")
    cfg = load_config()
    fcfg = cfg["features"]
    seg = load_segments(cfg, with_eeg_only=True)
    t = np.load(PROJECT_ROOT / fcfg["template_file"])
    names = list(t["names"])
    versions = {"per_condition": {c: t[c] for c in CONDITIONS},
                "common": {c: t["combined"] for c in CONDITIONS}}
    out_dir = PROJECT_ROOT / cfg["data"]["processed_dir"]
    cache = out_dir / "replication_measures.pkl"          # back-fitting is slow; reuse if present
    if cache.exists():
        results = pickle.load(open(cache, "rb"))
    else:
        results = {v: ([], {}) for v in versions}
        for s in sorted(seg["subject"].unique()):
            raws = load_segment_raws(s, seg, cfg)
            for v, maps in versions.items():
                rows, trans = subject_measures(raws, maps, names, fcfg)
                results[v][0].extend({"subject": s, **r} for r in rows)
                results[v][1][s] = trans
            print(f"subject {s} done")
        pickle.dump(results, open(cache, "wb"))
    for v, (rows, trans) in results.items():
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / f"replication_{v}_parameters.csv", index=False)
        tab = anova_table(df, names)
        tab.to_csv(out_dir / f"replication_{v}_anova.csv", index=False)
        with open(out_dir / f"replication_{v}_transitions.txt", "w") as f:
            for target in ["E", "C"]:
                for direction in ["to", "from"]:
                    _, a = transition_anova(trans, names, target, direction)
                    f.write(f"\n== transitions {direction} {target} ==\n{a.round(4).to_string()}\n")
        print(f"\n### {v}: unlabelled {100 * df['unlabelled'].mean():.1f}% of samples")
        print(tab[["parameter", "map", "boredom", "flow", "frustration", "F", "p", "np2"]].to_string(index=False))


if __name__ == "__main__":
    main()
