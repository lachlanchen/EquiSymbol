import math
from types import SimpleNamespace
import torch
from torch import nn
import pytest
from equisymbol.visual_dialogue import reading_gain as g
from research.reading_gain import study as s, trial, optimise as o, replay, fit


def test_replay_of_tiny_first_update(monkeypatch):
    torch.set_num_threads(1)
    layers = nn.ModuleList(nn.Module() for _ in range(g.START + g.BLOCKS))
    for _, i, key in g.address():
        layer = nn.RMSNorm(g.WIDTH, dtype=torch.bfloat16)
        layer.weight.requires_grad_(False)
        # The first warmup displacement is below half of a bfloat16 increment.
        layer.weight.copy_(torch.linspace(0.3, 0.49, g.WIDTH))
        setattr(layers[i], key, layer)
    model = SimpleNamespace(language_model=SimpleNamespace(layers=layers))
    net = SimpleNamespace(
        model=model, lm_head=nn.Linear(1, 2), parameters=lambda: layers.parameters()
    )
    labels = [[o.l.prompt.END]] * 8
    rng = torch.Generator().manual_seed(3246)
    arrays = [
        (
            torch.randn((8, 1, g.WIDTH), generator=rng, dtype=torch.bfloat16),
            None,
            None,
            [1] * 8,
            labels,
        )
        for _ in range(2)
    ]

    def complete(m, x, p):
        return sum(
            getattr(m.language_model.layers[k], name)(x) for _, k, name in g.address()
        )

    def reverse(head, top, *more):
        grad = top.float().sign().to(top)
        return grad, torch.tensor([1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 1.0, 0.0, 1.0, 6.0])

    monkeypatch.setattr(o, "first", lambda *a: iter(arrays))
    monkeypatch.setattr(trial.n, "complete", complete)
    for name, fn in dict(
        suffix_only=lambda *a: 123,
        classifier=lambda *a: net.lm_head,
        hierarchy=lambda *a: None,
        backproject=reverse,
    ).items():
        monkeypatch.setattr(o.l, name, fn)
    check = trial.exercise(net, [], {}, {"groups": {"ink": {}}})
    assert check["positions"] == 16 and check["applications"] == 40
    assert max(check["gradient_relative"].values()) < 1e-5
    assert (
        check["changed"] == 0
        and check["discarded_probe"]["changed"] > 0
        and check["resident"] == 123
        and check["exact_merged"]
    )
    a, op = o.fresh(torch.device("cpu"))
    row = o.step(net, a, op, iter(arrays), None, 1)
    assert row == check["step"] and row["lr"] == o.rate(1)
    assert g.identity(a.freeze(model)) == check["updated"]
    with pytest.raises(ArithmeticError):
        o.check_updates([dict(row, lr=0.3)], [[[0]]], [{"y": [0]}])
    assert s.FILE == g.FILE and fit.g.COUNT == 81920


def test_operator_bound_recovered_from_full_svd():
    torch.set_num_threads(1)
    a = torch.Generator().manual_seed(126)
    blocks = [
        torch.randn((n, 100), generator=a, dtype=torch.double) for n in (105, 112, 247)
    ]
    delta = torch.randn(100, generator=a, dtype=torch.double)
    raw = torch.cat(blocks) * delta
    info = replay.operator(blocks, delta)
    svals = torch.linalg.svdvals(raw)
    e = float(svals.square().sum())
    assert math.isclose(info["energy"], e, rel_tol=1e-12)
    assert math.isclose(info["h"], float((svals**4).sum()), rel_tol=1e-12)
    assert info["bounds"]["14"] > 0
    for rank, y in info["bounds"].items():
        assert y <= float(svals[int(rank) :].square().sum()) / e + 1e-12
    empty = replay.operator(blocks, torch.zeros_like(delta))
    assert empty["energy"] == 0 and empty["participation"] is None
    ones = replay.operator([torch.eye(128)], torch.ones(128))
    assert ones["participation"] == 128


def test_rounding_and_zero_channels():
    q = torch.linspace(-2, 2, 5001).bfloat16()
    z = torch.sin(q.float() * 3.0)
    new = g.rescale(q.float(), z).to(q)
    u = replay.compare(q, z, new)
    assert u["changed"] > 0 and u["real_ratio"] <= 1.01
    assert abs(u["real_component"]) <= 1e-12
    with pytest.raises(ArithmeticError):
        replay.compare(q, z, q)


def test_row_has_distinct_base_and_operator_energy():
    q = torch.tensor([1.0, 1.5, 0.5], dtype=torch.bfloat16)
    z = torch.tensor([-0.8, 0.3, 0.5])
    b = g.rescale(q.float(), z).to(q)
    delta = b.double() - q.double()
    row = dict(**replay.compare(q, z, b), **replay.operator([torch.eye(3)], delta))
    assert row["base_energy"] == 3.5
    assert row["energy"] == row["direct"] == float(delta.square().sum())
