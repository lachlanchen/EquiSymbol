"""Physical credit stays attached to the chosen glyphs."""

import numpy as np
from research.unified_ink.grade import measure, delta


def test_centres():
    text = "中 國，札記"
    centres = dict(boxes=[(i + 0.5, 0.5) for i in range(6)])
    boxes = [[i, 0, i + 1, 1] for i in range(6)]
    r = dict(text="中國", status="answer", interval=[0, 3])
    assert measure(r, text, [(0, 3)], centres, boxes) == dict(
        exact=1, placed=1, f1=1.0, delivered=1
    )
    x = measure(dict(r, interval=[4, 6]), text, [(0, 3)], centres, boxes)
    assert x["exact"] and not x["placed"]
    assert not measure(dict(r, status="limit"), text, [(0, 3)], centres, boxes)["exact"]
    assert not measure(None, text, [(0, 3)], centres, None)["exact"]


def test_cluster():
    first = [
        dict(
            i=i,
            ask=j,
            face=k,
            delivered=1,
            exact=int(i < 64),
            placed=0,
            f1=float(i < 64),
        )
        for i in range(128)
        for j in (0, 1)
        for k in ("a", "b")
    ]
    typed = [
        dict(i=i, ask=j, face="", delivered=1, exact=0, placed=0, f1=0.0)
        for i in range(128)
        for j in (0, 1)
    ]
    d = delta(first, typed, False)
    assert (
        d["exact"]["point"] == 0.5
        and d["exact"]["gain"] == 256
        and d["exact"]["loss"] == 0
    )
    assert "placed" not in d
    assert np.isclose(d["exact"]["low"], 0.4140625, atol=0.01)
    assert d["f1"] == d["exact"]
