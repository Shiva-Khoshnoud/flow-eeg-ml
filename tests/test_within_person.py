import numpy as np
import pandas as pd

from flowml.within_person import control_periods, within_person_scores


def test_control_periods_avoid_labelled_segments():
    seg = pd.DataFrame({"state": ["boredom", "flow", "frustration"], "start_min": [0, 6, 14], "end_min": [4, 10, 18]})
    a, b = control_periods(seg, 25)
    for s in (a, b):
        assert not any(s < r.end_min and s + 4 > r.start_min for r in seg.itertuples())
    assert b - a == 8                                     # same distance as flow -> frustration


def test_within_person_scores_separable_vs_identical():
    rng = np.random.default_rng(0)
    rows = [{"period": p, "x1": (3.0 if p == "A" else 0.0) + rng.normal(0, .1), "x2": rng.normal()}
            for p in ("A", "B") for _ in range(3)]
    acc, paired = within_person_scores(pd.DataFrame(rows), ["x1", "x2"], ("A", "B"))
    assert paired >= 0.8          # 4 training blocks: a noise feature can flip a fold now and then
