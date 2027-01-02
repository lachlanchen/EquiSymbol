"""Independent answer and location calculation on a repeated word and on a true refusal."""

from research.open_quote.check import comparisons, independent
from research.open_quote import grade
from research.open_quote.reopen import reply
import pytest


def test_counts():
    a = reply(
        dict(
            text="ô",
            status="answer",
            interval=[2, 3],
            matches=2,
            glyphs=1,
            stop="eos",
            packet="x",
            quote="y",
        ),
        None,
    )
    a["local"] = 1
    doc = ("ô ô", [[5, 5], None, [25, 5]], [[0, 0, 10, 10], None, [20, 0, 30, 10]])
    r = comparisons(a, True, ["ô"], "vi", doc)
    assert r["located"] == r["exact"] == r["copied"] == 1
    a["interval"] = [1, 2]
    r2 = comparisons(a, True, ["ô"], "vi", doc)
    assert r2["exact"] == 1 and not r2["located"]
    x = reply(None, "width")
    assert comparisons(x, False, [], "en", None)["ok"] == 0
    x["stop"] = "eos"
    assert comparisons(x, False, [], "en", None)["ok"] == 1
    g = []
    for j in range(8):
        d = {k: r if (k == "shared" and j < 4) else r2 for k in grade.SET}
        g.append(
            dict(group=j // 2, pair=j // 2, positive=True, anonymous=j % 2, answers=d)
        )
    table = grade.compare(g)
    assert independent(g, table) == (12, 0.0)
    table["against"]["frozen"]["located"]["low"] = 0.05
    with pytest.raises(AssertionError):
        independent(g, table)
