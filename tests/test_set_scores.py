import pytest
from research.answer_sets import grade as g, verify as v


@pytest.mark.parametrize(
    ("reply", "reference", "exact", "hits", "f"),
    [
        (None, [[]], False, 0, 0.0),
        ([], [[]], True, 0, 1.0),
        ([None], [[]], False, 0, 0.0),
        (["A", "A"], [["a", "a"]], False, 1, 2.0 / 3),
        (["a", "b"], [["a"], ["B", "A"]], True, 2, 1.0),
        (["天空。", "西 安"], [["西安!", "天空"]], True, 2, 1.0),
    ],
)
def test_compare(reply, reference, exact, hits, f):
    x = g.score(reply, reference)
    assert x == v.recompute(reply, reference)
    assert (x["exact"], x["matched"], x["f1"]) == (exact, hits, f)


def test_paired():
    data = []
    for i in range(27):

        def rec(x):
            return {
                m: {
                    k: g.score(
                        ["A"] if (i + len(m) + len(k) + x) % 3 else [], [["B", "A"]]
                    )
                    for k in g.ACTIONS
                }
                for m in g.MODES
            }

        data.append(
            dict(
                group=i // (1 + i % 4),
                scores=dict(first=rec(1), pooled=rec(2)),
                conditional=g.score(["B", "A"], [["A", "B"]]),
            )
        )
    x = g.paired(data, True, 237)
    assert v.resample(data, x, 237) < 1.0e-12
    x["pooled-first"]["exact"]["ci"][0] = -20.0
    with pytest.raises(AssertionError):
        v.resample(data, x, 237)
