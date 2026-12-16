"""Check the full path from ink and a lifted interval to a student update."""

from math import ceil
from types import SimpleNamespace
import torch
import pytest

from test_visual_language import files, system  # noqa: F401
from research.folded_writing import train
from research.folded_writing.train import e


@pytest.mark.parametrize("n", [e.FULL, e.SHORT])
def test_budget_and_rates(n):
    ids = train.sequence(n)
    assert len(set(ids)) == e.SPREAD
    assert (ids[0], ids[-1]) == (0, n - 1)
    assert e.steps(ceil(0.03 * n), n) == 1.0
    assert abs(e.steps(n, n) - 0.08) < 1.0e-15
    assert e.steps(1, n) > 0.0
    with pytest.raises(ValueError):
        e.steps(n + 1, n)
    run = dict(
        steps=n,
        positions=ids,
        actions=555,
        draws=60,
        schedule=dict(stress={"x": 33, "y": 33}, updates=n),
        stress=[33],
        gradient_page=0.02,
        gradient_decoder=0.03,
        initial=dict(initial=dict(state="a", parameters=e.pen.PEN_SIZE)),
        discarded=dict(state="b", parameters=e.pen.PEN_SIZE),
        duration=e.SPREAD / 10,
        reset=True,
    )
    run["projected"] = n * run["duration"] / e.SPREAD
    assert train.eligible(run)
    slow = dict(run, duration=e.SPREAD * 0.4)
    slow.update(projected=n * slow["duration"] / e.SPREAD)
    assert not train.eligible(slow)
    with pytest.raises(AssertionError):
        train.eligible(dict(run, gradient_page=0.0))


def probe(bank):
    learn = e.student.learn
    p = learn.pen
    pixels = torch.rand(2, 12, 384)
    roles = torch.zeros(2, 12, dtype=torch.int64)
    roles[:, 0] = 1
    roles[0, 11] = p.SOURCE_PAD
    event = torch.tensor([[p.DRAW, p.LIFT, p.DRAW, p.HALT], [p.DRAW, p.LIFT, p.HALT, p.IGNORE]])
    start = torch.tensor([[0, 2, 0, 0], [0, 6, 0, 0]])
    end = torch.tensor([[0, 3, 0, 0], [0, 8, 0, 0]])
    labels = torch.tensor([[0, 0, 1560, 0], [len(bank) - 1, 0, 0, 0]])
    ink = bank[labels]
    hist = learn.history(
        learn.as_bytes(pixels[..., 128:]), ink, event, start, end, torch.Generator().manual_seed(23)
    )
    b = learn.Input(pixels, roles, hist, event, ink.float() / 255.0, torch.zeros_like(event), start, end)
    return b, torch.tensor([0, 2, 4]), labels[event == p.DRAW], 7


def test_gradient_and_serialization(monkeypatch, system):  # noqa: F811
    bank = e.student.src.pictures()
    sample = probe(bank)
    monkeypatch.setattr(e.student, "sample", lambda *args: sample)
    net = e.pen.new(system.context, bank)
    teacher = e.pen.Writer(canvas=e.pen.small_pen.model.glyph_law.Shared(bank))
    keep = e.pen.inherit(net, teacher)
    teacher.eval().requires_grad_(False)
    meta = {"teacher": {"selected": e.student.src.state(teacher)}}
    monkeypatch.setattr(e, "initial", lambda device, info: (net, teacher, system.context, keep))
    data = SimpleNamespace(device="cpu", plan=SimpleNamespace(batch=[dict(active=14)] * e.SHORT))
    worker = e.Worker(data, meta)
    first = worker.check()
    logs = []
    for k in (0, 1):
        numbers, active, draws = worker.update(k)
        assert active == 14 and draws == 6
        logs.append(numbers)
        assert numbers[-2:].min() > 0
        assert all(p.grad is not None for p in net.parameters())
        assert worker.check() == first
    assert all(p.down.weight.grad.abs().max() > 0 for p in net.page.adapters)
    assert len(worker.opt.state) == e.pen.unique(net)
    assert e.student.src.state(net) != first["initial"]
    assert torch.isfinite(torch.stack(logs)).all()
    row = train.describe(logs, 28, 12, 2, 0.3)
    assert row["updates"] == 2 and row["mean"] > 0 and row["weighted"] > 0
