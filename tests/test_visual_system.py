"""Exercise the model surface without inspecting benchmark outputs."""

from dataclasses import replace

import pytest
import torch
from torch import nn
from equisymbol import visual_system as m


def configuration():
    return m.Configuration("joint", "ordinary", "recall", "folded", True)


def test_composition_budget():
    cfg = configuration()
    assert sum(cfg.inventory().values()) == 21_256_994 + 9472
    assert sum(replace(cfg, drawing="canvas").inventory().values()) == 21_256_994
    assert sum(replace(cfg, drawing="shared", pen="guided").inventory().values()) == 21_156_826
    assert sum(replace(cfg, drawing="shared", pen="context").inventory().values()) == 21_222_362
    assert (
        sum(m.Configuration("local", "original", "shared", "guided", False).inventory().values())
        == 20_732_233
    )
    for bad in [dict(pen="shape"), dict(reuse=1), dict(scanner="local"), dict(drawing="other")]:
        with pytest.raises(ValueError):
            replace(cfg, **bad)


def test_serialization_independent_signature():
    a = torch.tensor([0.0, 1.0])
    b = torch.tensor(3)
    expected = m.signature({"tensor": a, "n": b})
    assert expected == m.signature({"n": b, "tensor": a.clone()})
    for t in [a.long(), a[None], a.flip(0), torch.tensor([-0.0, 1.0])]:
        assert expected != m.signature({"tensor": t, "n": b})
    with pytest.raises(ValueError):
        m.signature({})


def test_definition_of_the_shared_trunk():
    state = {
        name: torch.tensor(1)
        for name in (
            "reader.names.a",
            "reader.canvas.a",
            "reader.encoder.b",
            "reader.late.w",
            "reader.gains",
            "reader.length",
            "pen.proj",
            "joint.location",
        )
    }
    groups = m.blocks(state)
    assert groups["shared"] == m.signature({"names.a": torch.tensor(1), "encoder.b": torch.tensor(1)})
    for role, tensor in [
        ("pen", "pen.proj"),
        ("spans", "reader.late.w"),
        ("drawing", "reader.gains"),
        ("joint", "joint.location"),
        ("shared", "reader.names.a"),
    ]:
        other = m.blocks({**state, tensor: torch.tensor(2)})
        assert [k for k in other if groups[k] != other[k]] == [role]
    with pytest.raises(ValueError):
        m.blocks({"oracle.answer": torch.ones(1)})


def test_strict_tensors():
    def take(t):
        return m.take(nn.Linear(2, 1, bias=False), "pen", t, "cpu")

    for x in [
        None,
        torch.ones(1, 2, dtype=torch.float64),
        torch.ones(1),
        torch.full((1, 2), float("nan")),
    ]:
        with pytest.raises(ValueError):
            take({"pen.weight": x})
    q = {"pen.weight": torch.tensor([[0.5, -0.25]])}
    a = take(q)
    assert not q and not a.training and not a.weight.requires_grad
    assert a(torch.ones(1, 2)).item() == 0.25
