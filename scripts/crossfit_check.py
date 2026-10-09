"""Do the per-condition microstate effects come from the EEG or from the condition-specific maps?

Fits each condition's group maps to each condition's EEG (3 x 3) and runs a 2-way RM ANOVA
(data condition x map set) per map and parameter.
  large 'data' effect -> the EEG differs between conditions
  large 'maps' effect -> the parameter changes because the maps differ

    python scripts/crossfit_check.py
Writes data/processed/crossfit_parameters.csv and crossfit_anova.csv.
"""
import mne
import numpy as np
import pandas as pd
import pingouin as pg

from flowml.config import PROJECT_ROOT, load_config
from flowml.microstates import backfit, load_segment_raws, segment_parameters
from flowml.replication import CONDITIONS, PARAM_UNITS
from flowml.segments import load_segments


def main():
    mne.set_log_level("ERROR")
    cfg = load_config()
    fc = cfg["features"]
    seg = load_segments(cfg, with_eeg_only=True)
    t = np.load(PROJECT_ROOT / fc["template_file"])
    names = list(t["names"])
    rows = []
    for s in sorted(seg["subject"].unique()):
        for dcond, raw in load_segment_raws(s, seg, cfg).items():
            X = raw.get_data()
            for mcond in CONDITIONS:
                lab, corr = backfit(X, t[mcond], fc["min_corr"], fc["reject_segments_up_to"])
                p = segment_parameters(lab, corr, X, len(names), raw.info["sfreq"])
                rows += [{"subject": s, "data": dcond, "maps": mcond, "map": n, **p[i]} for i, n in enumerate(names)]
    d = pd.DataFrame(rows)
    out_dir = PROJECT_ROOT / cfg["data"]["processed_dir"]
    d.to_csv(out_dir / "crossfit_parameters.csv", index=False)
    res = []
    for n in names:
        for param, (label, scale) in PARAM_UNITS.items():
            x = d[d["map"] == n].assign(y=lambda z: z[param] * scale)
            a = pg.rm_anova(x, dv="y", within=["data", "maps"], subject="subject", effsize="np2").set_index("Source")
            res.append({"map": n, "parameter": label,
                        "np2_data": a.loc["data", "np2"], "p_data": a.loc["data", "p_unc"],
                        "np2_maps": a.loc["maps", "np2"], "p_maps": a.loc["maps", "p_unc"],
                        "np2_interaction": a.loc["data * maps", "np2"]})
    r = pd.DataFrame(res)
    r.to_csv(out_dir / "crossfit_anova.csv", index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
