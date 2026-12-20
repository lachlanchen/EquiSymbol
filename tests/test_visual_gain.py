from types import SimpleNamespace
import hashlib

import pytest
import torch
from torch import nn
import numpy as np
from research.visual_gain import planes, regress
from equisymbol.visual_dialogue import network as n, benefit as b


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.mlp = nn.Module()
        for name in n.PROJECTIONS:
            child, leaf = name.split(".")
            setattr(getattr(self, child), leaf, nn.Linear(2, 2, bias=False))
            nn.init.eye_(self.get_submodule(name).weight)

    def forward(self, x):
        for k in n.PROJECTIONS:
            x = self.get_submodule(k)(x)
        return x


def fake():
    net = SimpleNamespace(
        language_model=SimpleNamespace(layers=[Block()]), training=False
    )
    d = n.Update(net, blocks=1, rank=1)
    with torch.no_grad():
        for branch in d.deltas.values():
            branch.reduce.fill_(1)
            branch.expand.fill_(1)
    return net, d.eval()


def test_decide_before_feedback():
    net, d = fake()
    y = net.language_model.layers[0]
    gate = b.Policy(d, torch.tensor([1.0, 0.0, 0.0], dtype=torch.double), start=0)
    x = torch.tensor([[[-3.0, 0.0], [2.0, 0.0]], [[4.0, 0.0], [-2.0, 0.0]]])
    with d.apply_to(net):
        all_update = y(x)
    baseline = y(x)
    with gate.apply_to(net):
        assert torch.equal(y(x), torch.stack([all_update[0], baseline[1]]))
        assert torch.equal(
            y(-x[:, -1:]), -torch.stack([all_update[0, -1:], baseline[1, -1:]])
        )
        with pytest.raises(RuntimeError):
            with gate.apply_to(net):
                pass
    assert torch.equal(y(x), baseline)
    with gate.apply_to(net):
        assert torch.equal(y(-x), -torch.stack([baseline[0], all_update[1]]))
    assert torch.equal(gate.state, -x[:, -1])


def test_probe():
    net, d = fake()
    x = torch.randn(2, 3, 2)
    a = b.Policy(start=0)
    p = b.Policy(d, start=0)
    with a.apply_to(net):
        y = net.language_model.layers[0](x)
    with p.apply_to(net):
        z = net.language_model.layers[0](x)
    assert not torch.equal(y, z)
    assert torch.equal(a.state, p.state)
    with pytest.raises(AssertionError):
        with p.apply_to(net):
            raise AssertionError
    assert not d.in_use
    assert not net.language_model.layers[0]._forward_pre_hooks


def test_regression():
    x = np.array([[1, 2], [0.0, 0.0], [-1, 1], [0, 5.0]])
    y = np.array([0.5, -1.0, 1.0, 0.25])
    w, stats = regress.estimate(x, y)
    assert stats["objective"] < stats["constant_objective"]
    t = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    z = np.vstack([np.c_[t, np.ones(len(x))], np.c_[np.eye(2), np.zeros(2)]])
    assert np.allclose(np.linalg.lstsq(z, np.r_[y, 0, 0], rcond=None)[0], w)
    assert np.allclose(b.value(torch.tensor(x), torch.tensor(w)), z[:4] @ w)
    with pytest.raises(ValueError):
        regress.estimate(x, y + 2)


def test_coefficient_pin(tmp_path):
    raw = np.zeros(b.WIDTH + 1, dtype="<f8").tobytes()
    fn = tmp_path / "state"
    fn.write_bytes(raw)
    key = hashlib.sha256(raw).hexdigest()
    assert b.restore(fn, key, "cpu").shape == (b.WIDTH + 1,)
    fn.write_bytes(raw + b"!")
    with pytest.raises(ValueError):
        b.restore(fn, key, "cpu")


def test_plan():
    rows = [
        dict(index=i, limit=t, shape=dict(ids=[1] * n))
        for i, (n, t) in enumerate([(16, 1)] * 9 + [(3100, 1), (100, 2)])
    ]
    assert list(map(len, planes.plan(rows))) == [8, 1, 1, 1]
    rows[0]["shape"]["ids"] *= 300
    with pytest.raises(ValueError):
        planes.plan(rows)
