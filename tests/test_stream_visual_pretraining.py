"""Training-side controls. The image of a masked target never reaches the context encoder."""

from types import SimpleNamespace
import numpy as np
import torch
import pytest
from research import stream_visual_pretraining as t
from radial.stream_visual_encoder import Painter, Configuration, MASK
from radial.stream_scalar import split


@pytest.fixture(scope="module")
def views():
    generator = torch.Generator().manual_seed(16)

    def rand(n):
        return torch.rand(n, 384, generator=generator)

    typed = dict(keys=torch.tensor([0, 65, 66, 0x9F8D, 0x10FFFF]), canonical=rand(5))
    return t.Images(typed, rand(4 * 9).view(4, 9, 384), torch.arange(30).view(10, 3) % 9, "cpu")


def test_input_does_not_contain_the_answer(views):
    a = torch.full((2, t.WINDOW), 65, dtype=torch.int32)
    for d in t.BLOCKS:
        b = views.task(a, d, 73)
        assert b.ink.shape == (2, t.COUNT, 256) and b.valid.all() and b.supported.all()
        assert b.inputs[b.roles == MASK].abs().sum() == 0
        assert b.sites.unique(dim=1).size(1) == t.COUNT
        changed = views.task(torch.where(b.roles == MASK, 66, a), d, 73)
        assert torch.equal(b.inputs, changed.inputs)
        assert torch.equal(b.roles, changed.roles)
        assert torch.equal(b.sites, changed.sites)
        assert not torch.equal(b.ink, changed.ink)
        assert not torch.equal(b.targets, changed.targets)


def test_rare_and_structural_rows(views):
    a = torch.tensor(([0, t.EDGE, 65, 0x10FFFF, t.EMPTY, 0x9F8D] * (t.WINDOW // 6)))[None]
    b = views.task(a, 2, 3, "typed")
    marks = a.gather(1, b.sites)
    assert torch.equal(b.valid, marks < t.EDGE)
    assert torch.equal(b.supported, (marks == 65) | (marks == 0))
    assert torch.equal(b.ink[marks == 0x10FFFF][0], views.ink[4, 128:])
    for k in [0, 65, 0x9F8D, 0x10FFFF]:
        assert tuple(b.targets[marks == k][0].tolist()) == split(k)
    with pytest.raises(ValueError):
        views.task(a + 1 - 1, 9, 3, "typed")
    with pytest.raises(ValueError):
        views.task(torch.full_like(a, 999), 2, 3, "typed")


def test_update_and_accounting(views):
    torch.manual_seed(800)
    model = Painter(Configuration(channels=16, restore=32, heads=2, depth=2, hidden=64))
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    example = np.full((2, t.WINDOW), 65, dtype=np.int32)

    def fetch(j):
        return t.fetch(views, example, j)

    initial = [v.detach().clone() for v in model.parameters()]
    losses = t.update(model, opt, SimpleNamespace(world=1, rank=0), 2, 0.001, fetch, False)
    values = t.report(losses[1:-1])
    assert values["masked"] == t.HIDDEN * 4 and values["total"] == 4 * t.COUNT
    assert losses.isfinite().all() and losses[0] > 0 and losses[-1] > 0
    assert all(not torch.equal(a, b) for a, b in zip(initial, model.parameters(), strict=True))
