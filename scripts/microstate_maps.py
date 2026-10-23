"""Microstate maps used by scripts/microstate_features.py and scripts/crossfit_check.py (2026-10-23).

1. Individual maps: for every participant and state, k = 6 maps from that segment's GFP peaks
   (modified k-means, polarity ignored; 1-40 Hz + Cartool spatial filter, settings in
   configs/default.yaml) -> data/processed/microstate_individual_maps.pkl
2. Reference maps: individual maps of all participants -> per-state group maps -> combined maps
   (the Cartool procedure). The combined maps are named A-F by matching them one-to-one to the
   paper's published Cartool maps (templates/cartool_ep, Khoshnoud et al. 2026), so the letters
   mean the same as in the paper; each state's maps are then named after the combined maps.
   -> the file in configs/default.yaml features.template_file

The reference maps only fix the names and order of the maps built inside each cross-validation
fold (from training participants only); they are not used to compute features.

    python scripts/microstate_maps.py           # everything (about 15 s per participant)
    python scripts/microstate_maps.py --reuse   # keep the saved individual maps, redo step 2
"""
import argparse
import pickle

import mne
import numpy as np

from flowml.cartool_io import LETTERS, load_paper_maps, name_like_paper
from flowml.config import PROJECT_ROOT, load_config
from flowml.microstates import group_maps, individual_maps, load_segment_raws, match_to_reference
from flowml.replication import CONDITIONS
from flowml.segments import load_segments

PAPER_MAPS = PROJECT_ROOT / "templates" / "cartool_ep"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true", help="reuse data/processed/microstate_individual_maps.pkl")
    args = ap.parse_args()
    mne.set_log_level("ERROR")
    cfg = load_config()
    fc, seed = cfg["features"], cfg["cv"]["seed"]
    f_indiv = PROJECT_ROOT / cfg["data"]["processed_dir"] / "microstate_individual_maps.pkl"
    if args.reuse:
        indiv, info = pickle.load(open(f_indiv, "rb"))
    else:
        seg = load_segments(cfg, with_eeg_only=True)
        indiv = {}
        for s in sorted(seg["subject"].unique()):
            raws = load_segment_raws(s, seg, cfg)
            indiv[s] = individual_maps(raws, fc, seed)
            info = next(iter(raws.values())).info
            print(f"sub-{s:02d}: individual maps done", flush=True)
        pickle.dump((indiv, info), open(f_indiv, "wb"))

    comb, per = group_maps(indiv, sorted(indiv), info, fc, seed)
    comb, r = name_like_paper(comb, load_paper_maps(PAPER_MAPS))
    per = {c: match_to_reference(per[c], comb)[0] for c in CONDITIONS}
    out = PROJECT_ROOT / fc["template_file"]
    np.savez(out, names=np.array(LETTERS), ch_names=np.array(info["ch_names"]), combined=comb, **per)
    print(f"{len(indiv)} participants; reference maps saved to {out.relative_to(PROJECT_ROOT)}")
    print("spatial |r| of each combined map with the paper's map of the same letter:")
    for c, v in r.items():
        print(f"  {c:12s}" + "  ".join(f"{l} {x:.2f}" for l, x in zip(LETTERS, v)))


if __name__ == "__main__":
    main()
