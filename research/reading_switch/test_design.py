"""Exercise the actual mixed-workload design with invented labels and no model."""

from collections import Counter
from itertools import permutations
import numpy as np
from . import study as s, grade, check, inputs
from .seal import identity, stage


def test_manifest():
    for f in inputs.binding():
        assert f
    blocks = list(s.blocks())
    assert len(blocks) == 48
    assert Counter(order for k, order, _ in blocks) == {
        k: 8 for k in permutations(s.ARMS)
    }
    assert sorted(j for _, _, batch in blocks for j in batch) == list(range(1056))
    assert stage({"logit": 0}, {"stop": "complete"}) == ("lines", "native")
    assert stage({"logit": -0.0001}, {"stop": "rejected"}) == ("rejected", "general")
    assert stage({"logit": 0.0001}, {"stop": "complete"}) == ("scan", "general")
    from equisymbol.reading_switch import Reply

    a = Reply("native", "rejected", None)
    assert identity(a.record())["text"] is None


def test_credits():
    def score(text, stop):
        return grade.credit(
            dict(
                reply=dict(
                    engine="native", text=text, answer=dict(marks=12), stop=stop
                ),
                ns=10,
            ),
            ["A1", "ß"],
        )

    assert score("a １", "complete")["exact"] == 1
    assert score("SS", "eos")["exact"] == 1
    assert score("SS", "limit")["exact"] == 0
    assert score(None, "complete")["exact"] == 0
    assert score("a2", "eos")["similarity"] == 0.5


def test_shift():
    rows = []
    mat = []
    for family, n in s.GROUPS.items():
        for k in range(n):
            iden = k // (2 if family == "screens" else 1)
            data = [int(k % 7 != 0), int(k % 3 != 0), int(k % 19 != 0)]
            if family == "forms":
                data = [1, int(k % 5 != 0), int(k % 8 != 0)]
            mat.append(data)
            rows.append(
                dict(
                    family=family,
                    unit=iden,
                    arms={a: {"exact": k} for a, k in zip(s.ARMS, data, strict=True)},
                )
            )
    out = grade.paired(rows)
    test = check.interval(np.asarray(mat), [x["unit"] for x in rows])
    for j, m in enumerate(s.ARMS[:2]):
        assert np.allclose(test[j], out[m], rtol=0, atol=1e-14)
        diff = np.array(mat)[:, 2] - np.array(mat)[:, j]
        tot = [int(x.sum()) for x in np.split(diff, [384, 640, 896])]
        cert = grade.shift.certificate(list(s.GROUPS), list(s.GROUPS.values()), tot)
        check.verify_shift(cert, diff)
