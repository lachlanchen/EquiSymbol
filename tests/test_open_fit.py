from types import SimpleNamespace
import numpy as np
import torch

from equisymbol.following_ink.model import Shape
from equisymbol.phrase_ink.model import Reader
from research.open_quote import training as a, fit, preflight


def tiny():
    torch.manual_seed(71003)
    tape = SimpleNamespace(
        abc=SimpleNamespace(indices={(i + 2,): i + 1 for i in range(128)})
    )
    shape = Shape(
        rows=143, choices=139, width=128, hidden=160, heads=1, head=128, kv=1, layers=1
    )
    net = Reader(shape).eval().requires_grad_(False)
    samples = [
        [267, 2, 3, 139, 268, 139, 0],
        [267, 4, 140, 139, 268, 4, 140, 0],
        [267, 139, 268, 0],
    ]
    ix = np.array(
        [[1, 0, 5, 2, 1, 1], [2, 7, 5, 3, 2, 2], [3, 15, 3, 1, 0, 1]], dtype="<i4"
    )
    return net, tape, ix, np.concatenate(samples).astype("<i4")


def test_equivalent_tables_reset():
    net, tape, ix, data = tiny()
    stamp = a.frozen(net)
    token = a.frames(a.create(net, tape, "frozen"))
    order, plan, checks = preflight.room(net, tape, ix, data, 256)
    assert len(order) == 3 and checks["initial"] == token and a.frozen(net) == stamp
    demo = a.compare(net, a.create(net, tape, "shared"), ix, data)
    assert max(d["abs_logit"] for d in demo) < 1.0e-3
    for variant in fit.FITS:
        current = a.create(net, tape, variant)
        assert checks["probes"][variant]["state"] == a.digest(current.state_dict())
        history, trained = fit.fit(
            net, current, data, a.take(ix, order, plan), len(plan)
        )
        assert (
            trained["targets"] == 6
            and trained["local"] == 2
            and len(history) == len(plan)
        )
        assert a.frozen(net) == stamp and a.frames(current) != token
        rows = list(fit.records(history, plan))
        assert (
            sum(k["decisions"] for k in rows) == 6
            and sum(k["local"] for k in rows) == 2
        )


def test_full_dictionary_parameter_counts():
    x = torch.randn(128, 2560)
    from equisymbol.open_quote.model import Registers

    for key, n in [("frozen", 0), ("shared", 5123), ("free", 655488)]:
        t = Registers(x, key)
        assert t.sizes()["fitted"] == n
