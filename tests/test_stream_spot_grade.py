import pytest
from research.grade_stream_spot import ARMS, VIEWS, summarize, close


def fixture(ink_loss=False):
    for i in range(128):
        for v in VIEWS:
            arms = {}
            for k in ARMS:
                good = k != "spell" or i < 24
                if v == "last":
                    good = not good
                if ink_loss and v == "drawing" and k == "ink" and i < 15:
                    good = False
                arms[k] = dict(
                    scores={n: good for n in ("title", "entry", "main", "grounded")},
                    consult=0.1,
                    write=0.2,
                    reading="fixture",
                    reused=None,
                )
            yield dict(
                i=i,
                language="en" if i % 2 == 0 else "zh",
                reverse=i % 4 >= 2,
                group=str(i),
                route=v,
                arms=arms,
                camera=0.01,
            )


def test_paired():
    r, d, c = summarize(list(fixture()), "ink")
    assert d["eligible"] and not d["ink_advantage"]
    assert not any(r["both"]["all"]["title"]["hits"].values())
    assert r["drawing"]["all"]["main"]["paired"]["ink-spell"]["gain"] == 104
    assert r["drawing"]["en"]["main"]["paired"]["ink-spell"]["gain"] == 52
    assert abs(c["ink"]["consult"] - 64) < 1.0e-8
    r, d, c = summarize(list(fixture(True)), "ink")
    # The two span variants see exactly the same cases.
    assert r["drawing"]["all"]["main"]["paired"]["ink-code"]["loss"] == 15
    assert d["eligible"]
    with pytest.raises(ValueError):
        close("")
