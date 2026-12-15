"""A selected span, a marginalized position and a one-mark oracle need not agree."""

from itertools import product
import numpy as np
from research import grade_external_drawing as g, reserve_drop_drawing as drop


def test_length_diagnostics():
    scores = np.full((5, 96), -np.inf)
    scores[0, 0] = 4
    scores[1, :3] = [3.9, 3.9, 3.9]
    scores[2, :2] = [2, 4.6]
    s = g.outcomes(dict(left=2, right=4), 1, 2, scores)
    assert not s["exact"] and not s["single"] and s["marginal"]
    d = g.outcomes(dict(left=2, right=4), 2, 3, scores)
    assert d["start"] and not d["width"] and not d["exact"] and d["includes"]


def test_article_sampling():
    x = np.array([[1.0, 2.0], [1.0, 2.0], [-1.0, -2.0]])
    answer = g.contrasts(x, ["a", "a", "b"], 38)
    assert np.allclose(answer[0], [1 / 3, -1, 1]) and np.allclose(answer[1], 2 * answer[0])


def test_eligibility():
    def group(group):
        modes = [("original", 0, False)] + [("four", t, b) for t, b in product(range(4), [False, True])]
        for m, t, b in modes:
            for j in (0, 1):

                def item(k):
                    exact = k == "worst" and not b
                    return {
                        **{v: exact for v in g.METRICS},
                        "left": j,
                        "right": j + 1,
                        "sha": str(exact),
                    }

                yield dict(
                    group=group,
                    mode=m,
                    blank=b,
                    scores={k: item(k) for k in g.ARMS},
                    cluster=str(group),
                    slot=j,
                    turn=t,
                )

    small = g.summarize(list(group(0)), 606330)
    assert not small["qualified"] and small["paired"]["worst-mean/complete"]["lower"] is None
    big = g.summarize([row for i in range(24) for row in group(i)], 606330)
    assert big["eligible"] and big["metrics"]["pictures"]["worst"]["pairs"] == 96


def test_clear_only():
    def find(w):
        return drop.extract("first season at sea", dict(types=["span"], spans=[w]))

    assert find("sea") is None and find("first") == [dict(answer_start=0, text="first")]
    assert find("fir") is None and find("st") is None
