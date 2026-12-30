"""Match the full answer, even when a small repeated reduction changes the winner."""

from collections import Counter

import numpy as np
import pytest

from equisymbol import turn_reader as t
from research.turn_memory.seal import common_scores


def test_last_bit_and_exact_answer():
    head = np.zeros(t.EXTRAS, dtype="<f4")
    head[0] = 3
    p = np.full((8, 4), 0.0, dtype="<f4")
    p[:, 1:3] = np.log(1.0 / 8)
    v = t.decision(t.ws.m.windows(8, 3), [(head, p)])
    assert v.left == 0
    r = dict(
        n=8,
        context=3,
        mode="neutral",
        start=0,
        stop=1,
        word=None,
        views=[("h", "a")],
        bank_mass=v.bank_mass,
        probability=v.probability,
        trace="trace",
    )
    payload = dict(
        trace=np.array([v.location, v.change], "<f8").tobytes(),
        a=p.tobytes(),
        h=head.tobytes(),
    )
    other = r | dict(views=[("h", "b")])
    p[2, 2] -= 2.0**-20
    payload["b"] = p.tobytes()
    log = Counter()
    common_scores(r, other, payload.__getitem__, None, log)
    assert log["different_floats"] == 1 and log["same_decision"] == 1
    p[0, 2] -= 2.0**-20
    payload["b"] = p.tobytes()
    assert t.decision(t.ws.m.windows(8, 3), [(head, p)]).left == 1
    with pytest.raises(AssertionError):
        common_scores(r, other | dict(start=1, stop=2), payload.__getitem__, None, log)
    p[0, 2] += 2.0**-20
    p[0, 3] = 1
    payload["b"] = p.tobytes()
    with pytest.raises(AssertionError):
        common_scores(r, other, payload.__getitem__, None, log)
    p[0, 3] = 0
    p[0, 0] = 1.0e-8
    payload["b"] = p.tobytes()
    with pytest.raises(AssertionError):
        common_scores(r, other, payload.__getitem__, None, log)
