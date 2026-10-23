"""Read Shiva's Cartool group maps (.ep: one row per map, one column per electrode, same electrode
order as the cleaned .bdf files) and put them in the paper's A-F order.

Row -> letter mapping was identified on 2026-10-08 by fitting the maps to the paper's own .bdf data:
the resulting GEV and time-coverage values per condition reproduce Table 1 of Khoshnoud et al. (2026)
closely (e.g. E coverage 10.45 / 7.73 / 12.26 % vs. 9.72 / 7.64 / 11.65 % in the paper).
Rows are first aligned to the boredom file (Cartool orders maps differently per condition).
"""
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from flowml.microstates import spatial_corr

EP_FILES = {"boredom": "Groupsegmentation2.012BD.06.(06).ep",
            "flow": "Groupsegmentation2.012FL.06.(06).ep",
            "frustration": "Groupsegmentation2.012FR.06.(06).ep"}
# boredom-file row (1-based) -> paper letter
BD_ROW_TO_LETTER = {6: "A", 3: "B", 1: "C", 2: "D", 4: "E", 5: "F"}
LETTERS = ["A", "B", "C", "D", "E", "F"]


def load_paper_maps(folder):
    """Return {condition: array (6 maps x 32 channels)} in A-F order."""
    folder = Path(folder)
    ep = {c: np.loadtxt(folder / f) for c, f in EP_FILES.items()}
    aligned = {"boredom": ep["boredom"]}
    for c in ("flow", "frustration"):
        corr = spatial_corr(ep["boredom"], ep[c])
        rows, cols = linear_sum_assignment(-corr)
        aligned[c] = ep[c][cols[np.argsort(rows)]]
    letter_to_row = {v: k - 1 for k, v in BD_ROW_TO_LETTER.items()}
    order = [letter_to_row[l] for l in LETTERS]
    return {c: m[order] for c, m in aligned.items()}


def name_like_paper(maps, paper):
    """Reorder maps (6 x channels) so row i matches the paper's map i (A-F), using the summed
    absolute spatial correlation with the paper's three per-condition map sets (one-to-one
    assignment); polarity is flipped to agree with the paper's boredom maps (polarity has no
    effect on back-fitting). Returns (reordered maps, {condition: matched |r| per map})."""
    corr = sum(spatial_corr(paper[c], maps) for c in paper)
    rows, cols = linear_sum_assignment(-corr)
    out = maps[cols[np.argsort(rows)]].copy()
    ref = paper["boredom"]
    for i in range(len(out)):
        if np.dot(out[i] - out[i].mean(), ref[i] - ref[i].mean()) < 0:
            out[i] = -out[i]
    return out, {c: np.diag(spatial_corr(paper[c], out)) for c in paper}
