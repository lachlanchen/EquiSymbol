"""Require both complete fits and the previous visual system."""

from research.customer_questions import emit as start
from equisymbol import window_system as ws
from . import study as s
from .study import c


def chain(pins, b):
    docs = {k: s.read(k, pin) for k, pin in zip(s.METHODS[1:], pins, strict=True)}
    p, h = start.replay("joint", start.s.JOINT)
    b.update(h)
    b.update(
        c.pins(
            [
                start.s.ROOT / "emit.py",
                start.s.ROOT / "study.py",
                *[s.path(k) for k in docs],
            ]
        )
    )
    joint = c.read(ws.DEFAULT / ws.RELEASE, p["weights"]["joint"])
    name = s.model("Joint")
    weights = {"Joint": c.check(ws.DEFAULT / name, joint["arms"]["joint"]["state"])}
    for arm, v in docs.items():
        assert v["verified"] and v["visits"] == v["plan"]["visits"]
        assert v["initial"] != v["terminal"] and v["parameters"] == joint["parameters"]
        assert all(
            v[k] == docs["Across"][k]
            for k in ("pin", "course", "plan", "parameters", "initial")
        )
        weights[arm] = s.file(v, s.model(arm))
    assert len({c.sha(x) for x in weights.values()}) == 3
    b.update(c.pins([ws.DEFAULT / ws.RELEASE, *weights.values()]))
    return weights, p["weights"]
