"""Independent gradients, the side channel, terminations and recovery."""

from types import SimpleNamespace as Spec
import pytest
import torch
from torch import nn

from equisymbol.document_eye import mark_transfer as m
from research.mark_transfer import learn as u, fit, turns


class Layer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.self_attn = nn.Module()
        self.mlp = nn.Module()
        for key in m.n.PROJECTIONS:
            a, b = key.split(".")
            setattr(getattr(self, a), b, nn.Linear(width, width, bias=False))

    def forward(self, x, **kw):
        q = self.self_attn.q_proj(x)
        v = self.self_attn.v_proj(x)
        dx = self.self_attn.o_proj((q.sigmoid() * v).cumsum(1) / 3)
        return x + dx + self.mlp.down_proj(x.sigmoid())


def exercise(monkeypatch):
    torch.manual_seed(611)
    width = 12
    monkeypatch.setattr(m, "WIDTH", width)
    core = nn.Module()
    lm = core.language_model = nn.Module()
    core.config = Spec(vision_config=Spec(deepstack_visual_indexes=[0]))
    lm.rotary_emb = lambda x, p: (x * 0, x * 0 + 1)
    lm.layers = nn.ModuleList(Layer(width) for _ in range(8))
    lm.norm = nn.LayerNorm(width)
    net = nn.Module()
    net.model = core
    net.lm_head = nn.Linear(width, 23, bias=False)
    net.eval().requires_grad_(False)
    inputs = u.Boundary(
        torch.randn(1, 9, width),
        torch.arange(9)[None, None].expand(4, 1, 9),
        torch.tensor([[0.0, 0.6, -0.2, -0.3, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        5,
        torch.tensor([5, 0, 1, 9]),
    )
    return net, inputs


def operation(net, x, systems, recompute):
    output = {}
    for k, (model, opt) in systems.items():
        opt.zero_grad(set_to_none=True)
        z = u.accumulate(net, model, x, 1, recompute)
        output[k] = z
        assert all(
            p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
        )
        opt.step()
    assert not any(p.grad is not None for p in net.parameters())
    return output


def test_gradients_and_continuation(monkeypatch, tmp_path):
    net, x = exercise(monkeypatch)

    def fresh():
        return u.fresh(net.model, torch.device("cpu"))

    ref = fresh()
    other = fresh()
    assert u.status(ref) == u.status(other)
    a = operation(net, x, ref, False)
    b = operation(net, x, other, True)
    assert torch.equal(a["image"], b["field"])
    assert u.status(ref) == u.status(other)
    assert other["field"][0].vector.grad.abs().max() > 0
    path = tmp_path / "save.pt"
    fit.snapshot(path, other, {"data": "a"}, [{"step": 1}], [{"stop": 1}])
    backup = fresh()
    digest = fit.c.sha(path)
    with pytest.raises(ValueError):
        fit.restore(path, backup, {"data": "b"}, required=digest)
    logs, segments = fit.restore(path, backup, {"data": "a"}, required=digest)
    assert logs == [{"step": 1}] and segments == [{"stop": 1}]
    a = operation(net, x, ref, True)
    b = operation(net, x, backup, False)
    assert a["field"][0] != a["image"][0]
    assert torch.equal(a["field"], b["field"])
    assert u.status(ref) == u.status(backup)
    fit.snapshot(path, ref, {"data": "a"}, logs + [{"step": 2}], [{"stop": 2}])
    with pytest.raises(ValueError):
        fit.restore(path, fresh(), {"data": "a"}, required=digest)


def test_lr_stop_and_turns():
    steps = 401
    assert u.fraction(steps, steps) == pytest.approx(0.1)
    assert u.fraction(21, steps) == 1
    assert u.fraction(1, steps) == 1 / 21
    logits = torch.arange(u.prompt.END + 2)
    panel = u.learn.panel_logits(logits)
    assert panel.numel() == u.prompt.PAD + 2
    assert panel[-2:].tolist() == [u.prompt.PAD, u.prompt.END]
    assert turns.lesson({"allowed": False}, None, None) == "prior_exclusion"
    assert (
        turns.lesson({"allowed": True}, dict(question="世" * 97), None)
        == "question_length"
    )
