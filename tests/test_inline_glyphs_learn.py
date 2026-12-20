"""Check both gradients and one actual fitted microbatch using fixture weights."""

from types import SimpleNamespace
from collections import Counter

import torch
import pytest
from research.inline_glyphs import fit, learn
from research.visual_library import learn as base
from equisymbol.visual_dialogue import inline as m, volume as v, prompt

pytest_plugins = ["test_visual_dialogue_session"]


def test_schedule():
    rows = [
        dict(j=i % 4, pool=pool, ids=[12] * (227 + i % 11), y=[1] * (i % 50 + 1))
        for pool in ("word", "sign")
        for i in range(512)
    ]
    plan = learn.order(rows)
    assert learn.order(rows) == plan
    assert len(plan) == 64 and all(learn.rate(i, 64) > 0 for i in range(1, 65))
    assert sorted(k for step in plan for g in step for k in g) == list(range(len(rows)))
    for step in plan:
        assert set(
            Counter((rows[i]["j"], rows[i]["pool"]) for g in step for i in g).values()
        ) == {2}
        for g in step:
            assert len(g) * max(base.size(rows[i]) for i in g) <= 4096
            assert sum(len(rows[i]["y"]) for i in g) <= 192
    with pytest.raises(ValueError):
        learn.order(rows[:-1])


def test_loss_and_readback(caller):
    tr = caller.trunk
    state = caller.delta.state_dict()
    plane = prompt.Plane.prepare(caller.proc, v.strip("x"), prompt.ASK)
    p = m.query(caller.proc, plane, plane)
    d = m.ports()
    y = [d.pictures[0], d.digits[0], d.pictures[2], prompt.END]
    rows = [dict(y=y, count=3, ids=p.ids)] * 16
    store = SimpleNamespace(turns=rows, prompt=lambda r: p)
    checks = []
    for arm in m.ARMS:
        net, op = learn.initialize(tr, arm, state, 64, blocks=1, rank=4)
        res = fit.equivalent(tr, store, net, [1, 2], blocks=1)
        assert res["changes"] == 6 and res["split"] == res["causal"] == 0
        record = learn.update(
            tr,
            net,
            op,
            store,
            [list(range(i, i + 4)) for i in range(0, 16, 4)],
            1,
            64,
            blocks=1,
        )
        assert record["labels"] == 64 and record["photos"] == 32
        assert torch.isfinite(net.switch.weight.grad).all()
        assert net.switch.weight.abs().sum() > 0 and net.switch.bias.grad is not None
        assert not net.update.in_use
        after = fit.equivalent(tr, store, net, [2], blocks=1)
        assert after["split"] == after["causal"] == 0
        checks.append(record)
    assert checks[0]["ce"] != checks[1]["ce"]


def test_reject_illegal(caller):
    net = m.Writer(caller.trunk, "flat", blocks=1, rank=4)
    for code in (m.ports().pictures[1], m.ports().unused[0], prompt.PAD, prompt.END):
        with pytest.raises(ValueError):
            learn.loss(
                caller.trunk,
                net,
                torch.empty(1, 10, 1),
                [4],
                [dict(y=[code, prompt.END], count=1)],
            )
