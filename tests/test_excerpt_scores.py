import pytest
from research.article_answers import grade as g, verify as v


@pytest.mark.parametrize(
    ("answer", "sites", "stop", "expected"),
    [
        ("blue whale", [1], "stop", (1, 1, 0, 0.5)),
        ("blue whale", [1, 2], "close", (1, 1, 1, 1)),
        ("blue whale", [1, 2], "cap", (0, 0, 0, 0)),
        ("", [2], "stop", (0, 0, 0, 0)),
        ("flying", [0], "stop", (0, 0, 0, 0)),
    ],
)
def test_overlap(answer, sites, stop, expected):
    facts = [
        dict(target="the blue whale", sites=[2], valid=True),
        dict(target="a blue bird", sites=[1], valid=True),
    ]
    a = dict(
        valid=bool(answer) and stop != "cap",
        text=answer,
        fields=sites,
        paper=17,
        stop=stop,
    )
    r = g.answer(a, facts, set(sites))
    assert v.metrics(a, facts, 17) == expected == tuple(r[k] for k in g.STATS)
    assert v.metrics(a, facts, 16)[2:] == (0.0, 0.0)


def test_pairing():
    rows = [
        dict(
            article=i % 4,
            outcomes={
                m: {k: float((i + j * 3) % 7) / 7 for k in g.STATS}
                for j, m in enumerate(g.METHODS)
            },
        )
        for i in range(21)
    ]
    result = g.deltas(rows, 4, 371)
    assert v.recount(rows, 371, g.s.SEED, result, 4) < 1.0e-12
    result["several-single"]["exact"]["ci"][1] = -1.0
    with pytest.raises(AssertionError):
        v.recount(rows, 371, g.s.SEED, result, 4)
