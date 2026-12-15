"""Compact extensions share the original state and preserve the physical scoring rule."""

from types import SimpleNamespace
from hashlib import sha256
import pytest
import torch
from equisymbol.edition import attach
from radial.ilm import residual as r


def test_tenth_budget():
    assert r.FULL == 82305 and r.GATE == 385 and r.COST == 640
    assert r.rank_for(r.FULL // 10) == 12 and 8065 <= r.FULL // 10 < 8705
    for b in (384, True, 1.0, 8000.5):
        with pytest.raises(ValueError):
            r.rank_for(b)
    for k in range(1, 129):
        x = 385 + 640 * k
        assert r.rank_for(x) == k
        assert r.rank_for(x - 1) == k - 1


@pytest.mark.parametrize("rank", [1, 4, 12, 128])
def test_same_state_logits_and_file(rank, tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3000 + rank)
        net = SimpleNamespace(
            start=torch.nn.Linear(384, 128, bias=False), slots=torch.nn.Linear(256, 280, bias=False)
        )
        parent = SimpleNamespace(writer=SimpleNamespace(model=net, device="cpu"), mode="address")
        init = r.Refinement(
            torch.randn(1, 384),
            torch.randn(1),
            torch.randn(rank, 384) * 0.03,
            torch.randn(rank, 256) * 0.03,
        )
        h = torch.randn(3, 5, 384)
        k = torch.randn(3, 7, 256)
    model = tmp_path / "residual"
    model.write_bytes(r.archive(init))
    pin = sha256(model.read_bytes()).hexdigest()
    budget = r.GATE + rank * r.COST
    with pytest.raises(ValueError):
        r.bind(net, model, pin, budget=budget - 1)
    add = r.bind(net, model, pin, budget=budget)
    ordinary = attach(parent, model, pin)
    assert ordinary.head.export() == add.export() == model.read_bytes()
    assert (
        add.count == budget
        and add.first.data_ptr() == net.start.weight.data_ptr()
        and add.second.data_ptr() == net.slots.weight.data_ptr()
    )
    g, score = ordinary.head.logits(h, k)
    dense = net.start.weight.T @ net.slots.weight[:128] + init.left.T @ init.right
    want = h @ dense @ k.transpose(1, 2) / (128**0.5)
    torch.testing.assert_close(score, want, atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(g, (h @ init.gate.T + init.offset).squeeze(2))
    with pytest.raises(ValueError):
        r.bind(net, model, "0" * 64)
