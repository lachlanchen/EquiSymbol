"""Local derivative, grouping, checkpoint and recovery checks on synthetic tensors."""

from types import SimpleNamespace as NS
from tempfile import TemporaryDirectory
from pathlib import Path

import pytest
import torch
from torch import nn

from research.question_contrast import learning as l, engine as e, train
from equisymbol.visual_dialogue import network as n, question_contrast as k


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.factor = nn.Parameter(torch.zeros(8))

    def forward(self, x, **kw):
        assert not kw["use_cache"] and kw["attention_mask"] is None
        return x + torch.sin(x) * (0.01 + self.factor)


def test_gradient_with_detached_inputs():
    net = NS(
        config=NS(vision_config=NS(deepstack_visual_indexes=[0, 1, 2])),
        language_model=NS(
            layers=nn.ModuleList([Block() for _ in range(36)]),
            rotary_emb=lambda x, p: p.float(),
            norm=nn.Identity(),
        ),
    )
    params = list(net.language_model.layers[26:].parameters())
    x = torch.linspace(-2, 2, 96).view(2, 6, 8)
    pos = torch.zeros(4, 2, 6, dtype=torch.long)
    a = n.complete(net, x, pos)
    b = l.suffix(net, x, pos)
    assert torch.equal(a, b)
    ga = torch.autograd.grad(a.square().sum(), params)
    gb = torch.autograd.grad(b.square().sum(), params)
    assert len(ga) == 10 and not x.requires_grad
    for i, j in zip(ga, gb, strict=True):
        assert torch.equal(i, j) and torch.isfinite(i).all() and torch.count_nonzero(i)


def test_first_different_fork():
    x = torch.zeros(5, 151936)
    r = ((7, 0, 151645), (7, 151645))
    p = l.Page(None, None, (), r, k.Fork(1, 0, (0, 1), (151645,)))
    x[1, 0] = 1
    x[4, 1] = 2
    c = l.baseline_diagnostics(x, p)
    assert c[:4].tolist() == [1, 1, 1, 1] and c[4] < 0.25 < c[5]


def test_page_order_and_weighting():
    seq = [
        dict(
            i=j,
            source=str(j),
            examples=[dict(turn=dict(ids=[1, 2]), target=[1, 151645])] * (1 + j % 2),
        )
        for j in range(21)
    ]
    x = e.train_schedule(seq)
    assert (
        x["questions"],
        x["pages"],
        x["labels"],
        x["distinct"],
        x["steps"],
        x["passed"],
    ) == (31, 21, 62, 21, 3, 93)
    assert x["sequence"] != e.train_schedule(seq[::-1])["sequence"]
    assert [len(v) for v in e.group(seq)] == [8, 8, 5]
    assert (
        l.rate(1, 512) == 0.001 / 32
        and l.rate(32, 512) == 0.001
        and l.rate(512, 512) == 0.0001
    )
    assert all(l.rate(i, 512) > l.rate(i + 1, 512) for i in range(32, 512))


def test_resumption(monkeypatch):
    with TemporaryDirectory() as d:
        monkeypatch.setattr(train, "RECOVERY", Path(d) / "test.pt")
        monkeypatch.setattr(train.s, "W", Path(d))
        opt = l.fresh(torch.device("cpu"))
        for module, op in opt.values():
            sum(t.sum() for t in module.parameters()).backward()
            op.step()
        train.persist("a", opt, [{}] * 32, [])
        other = l.fresh(torch.device("cpu"))
        assert l.identities(other) != l.identities(opt)
        with pytest.raises(ValueError):
            train.restore("x", other, 512)
        train.restore("a", other, 512)
        assert l.identities(other) == l.identities(opt)
        for arms in (opt, other):
            for module, op in arms.values():
                op.zero_grad(set_to_none=True)
                sum(t.sum() for t in module.parameters()).backward()
                op.step()
        assert l.identities(other) == l.identities(opt)
