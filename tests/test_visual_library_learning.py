from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F

from test_visual_trace import tiny
from equisymbol.visual_dialogue import columns, network as n, prompt, volume
from research.printed_questions.prepare import processor
from research.visual_library import learn


def test_mask_and_request_weight():
    trunk = tiny()
    xs = torch.randn((2, 5, 64), requires_grad=True)
    digits = tuple(range(15, 25))
    rows = [dict(count=2, y=[17, 15]), dict(count=3, y=[18, 17, 15])]
    result, total, hits = learn.loss(trunk, xs, [3, 2], rows, digits)
    a = n.projector(trunk, xs[0, 2:4])[:, 15:18]
    b = n.projector(trunk, xs[1, 1:4])[:, 15:19]
    one = F.cross_entropy(a, torch.tensor([2, 0]))
    two = F.cross_entropy(b, torch.tensor([3, 2, 0]))
    torch.testing.assert_close(result, one + two)
    torch.testing.assert_close(total, one * 2 + two * 3)
    g1 = torch.autograd.grad(result, xs)[0]
    g2 = torch.autograd.grad(one + two, xs)[0]
    torch.testing.assert_close(g1, g2)
    rows[1]["count"] = 2
    with pytest.raises(ValueError):
        learn.loss(trunk, xs, [3, 2], rows, digits)


def test_order():
    data = []
    for i in range(8192):
        for b in (0, 1):
            data.append(
                dict(
                    index=i,
                    j=i % 2,
                    rank=str(i // 2),
                    count=b,
                    planes=[0] * b + [i],
                    pool="sign" if i < 4096 else "word",
                    ids=range(514 + 35 * b),
                    y=[1, 2, 3],
                )
            )
    plan = learn.order(data)
    for groups in plan:
        assert sum(map(len, groups)) == 16
        assert sum(data[i]["count"] for g in groups for i in g) == 8
        assert sum(data[i]["pool"] == "sign" for g in groups for i in g) == 8
    rec = learn.summary(data, plan)
    assert len(plan) == 1024 and rec["max"] <= 4096
    assert learn.rate(64) == learn.RATE and learn.rate(1024) == pytest.approx(1e-5)
    data[1]["planes"][1] = -1
    with pytest.raises(ValueError):
        learn.order(data)


def test_one_actual_update():
    trunk = tiny()
    proc = processor()
    tab = columns.digits(proc.tokenizer)
    q = prompt.Plane.prepare(proc, volume.strip("氵"), prompt.ASK)
    title = columns.query(proc, q)
    page = columns.query(proc, q, q)
    a, b = (dict(count=0, y=[16, prompt.END]), dict(count=3, y=[tab[2], tab[0]]))
    cache = SimpleNamespace(
        digits=tab, turns=[a, b] * 8, prompt=lambda row: page if row["count"] else title
    )
    delta, op = learn.initialize(trunk, blocks=1, rank=4)
    old = learn.parent.digest(delta.state_dict())
    step = [list(range(0, 16, 2)), list(range(1, 16, 2))]
    rec = learn.update(trunk, delta, op, cache, step, 1, blocks=1)
    assert learn.parent.digest(delta.state_dict()) != old
    assert (
        rec["norm"] > 0
        and not delta.in_use
        and all(not p.grad for p in trunk.parameters())
    )
    assert rec["title"]["labels"] == rec["page"]["labels"] == 16
