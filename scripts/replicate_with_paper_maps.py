"""Fit the paper's own Cartool group maps (templates/cartool_ep) to the paper's own cleaned data
(data/raw/cartool_bdf), each condition's maps to that condition's files, as in the paper; then run
the paper's RM ANOVAs and the 3 x 3 cross-fit (every condition's maps on every condition's data).

    python scripts/replicate_with_paper_maps.py
Outputs: data/processed/paper_maps_{parameters,anova,crossfit_anova}.csv
"""
import mne
import pandas as pd
import pingouin as pg

from flowml.cartool_io import LETTERS, load_paper_maps
from flowml.config import PROJECT_ROOT, load_config
from flowml.microstates import backfit, load_cartool_segments, segment_parameters
from flowml.replication import CONDITIONS, PARAM_UNITS, anova_table, subject_measures
from flowml.segments import load_segments


def main():
    mne.set_log_level("ERROR")
    cfg = load_config()
    fc = cfg["features"]
    maps = load_paper_maps(PROJECT_ROOT / "templates" / "cartool_ep")
    subjects = sorted(load_segments(cfg)["subject"].unique())          # all 43, as in the paper
    rows, cross = [], []
    for s in subjects:
        raws = load_cartool_segments(s, cfg)
        r, _ = subject_measures(raws, maps, LETTERS, fc)
        rows += [{"subject": s, **x} for x in r]
        for dcond, raw in raws.items():
            X = raw.get_data()
            for mcond in CONDITIONS:
                lab, corr = backfit(X, maps[mcond], fc["min_corr"], fc["reject_segments_up_to"])
                p = segment_parameters(lab, corr, X, len(LETTERS), raw.info["sfreq"])
                cross += [{"subject": s, "data": dcond, "maps": mcond, "map": n, **p[i]} for i, n in enumerate(LETTERS)]
        print(f"subject {s} done")
    out = PROJECT_ROOT / cfg["data"]["processed_dir"]
    df = pd.DataFrame(rows)
    df.to_csv(out / "paper_maps_parameters.csv", index=False)
    tab = anova_table(df, LETTERS)
    tab.to_csv(out / "paper_maps_anova.csv", index=False)
    d = pd.DataFrame(cross)
    res = []
    for n in LETTERS:
        for param, (label, scale) in PARAM_UNITS.items():
            x = d[d["map"] == n].assign(y=lambda z: z[param] * scale)
            a = pg.rm_anova(x, dv="y", within=["data", "maps"], subject="subject", effsize="np2").set_index("Source")
            res.append({"map": n, "parameter": label, "np2_data": a.loc["data", "np2"], "p_data": a.loc["data", "p_unc"],
                        "np2_maps": a.loc["maps", "np2"], "p_maps": a.loc["maps", "p_unc"]})
    pd.DataFrame(res).to_csv(out / "paper_maps_crossfit_anova.csv", index=False)
    print(tab[["parameter", "map", "boredom", "flow", "frustration", "F", "p", "np2"]].to_string(index=False))


if __name__ == "__main__":
    main()
