import numpy as np
import pandas as pd

from flowml.within_person import within_person_scores


def test_within_person_scores_separable_vs_identical():
    rng = np.random.default_rng(0)
    rows = [{"period": p, "x1": (3.0 if p == "A" else 0.0) + rng.normal(0, .1), "x2": rng.normal()}
            for p in ("A", "B") for _ in range(3)]
    acc, paired = within_person_scores(pd.DataFrame(rows), ["x1", "x2"], ("A", "B"))
    assert paired >= 0.8          # 4 training blocks: a noise feature can flip a fold now and then


def test_context_span_stays_inside_the_span():
    from flowml.within_person import context_span
    assert context_span(20, 0, 60) == (10, 30)        # centred on the window [20, 30)
    assert context_span(0, 0, 60) == (0, 30)          # shifted right at the start of a block
    assert context_span(50, 0, 60) == (30, 30)        # shifted left at the end
    assert context_span(300, 300, 320) == (300, 20)   # span shorter than 30 s: the whole span, not 290-320


def test_window_scores_all_classifiers_find_a_clear_difference():
    import pytest
    from flowml.within_person import window_scores
    rng = np.random.default_rng(0)
    rows = [{"period": p, "block": b, "window": w,
             "x1": (2.0 if p == "flow" else 0.0) + rng.normal(0, .3), "x2": rng.normal()}
            for p in ("flow", "frustration") for b in range(3) for w in range(6)]
    d = pd.DataFrame(rows)
    for clf in ("logreg", "svm_rbf", "random_forest"):
        paired, auc = window_scores(d, ["x1", "x2"], clf)
        assert paired == 1.0 and auc > 0.9, clf
    noise = d.assign(x1=rng.normal(size=len(d)))
    paired, auc = window_scores(noise, ["x1", "x2"], "logreg")
    assert 0.0 <= paired <= 1.0 and auc == pytest.approx(0.5, abs=0.3)
