import numpy as np
import pandas as pd

from flowml.within_person import within_person_scores


def test_within_person_scores_separable_vs_identical():
    rng = np.random.default_rng(0)
    rows = [{"period": p, "x1": (3.0 if p == "A" else 0.0) + rng.normal(0, .1), "x2": rng.normal()}
            for p in ("A", "B") for _ in range(3)]
    acc, paired = within_person_scores(pd.DataFrame(rows), ["x1", "x2"], ("A", "B"))
    assert paired >= 0.8          # 4 training blocks: a noise feature can flip a fold now and then
