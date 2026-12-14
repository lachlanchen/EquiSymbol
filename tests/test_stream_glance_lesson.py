"""Gradient and control checks without access to evaluation material."""

import torch
from torch.nn import functional as F
import pytest

from radial.stream_visual_encoder import Painter, GLYPH, MASK
from radial.stream_visual_quotation import Quoter
from radial.stream_image_pointer import Page
from research.stream_visual_pretraining import Task
from research import stream_glance_lesson as lesson


def test_kl_mask_normalization_gradient_and_temperature():
    torch.manual_seed(0)
    a = torch.randn(7, 19, requires_grad=True)
    b = torch.randn_like(a, requires_grad=True)
    valid = torch.rand(7, 19) > 0.5
    valid[:, 3] = True
    temp = 2
    y = lesson.divergence(
        a.masked_fill(~valid, -torch.inf), b.masked_fill(~valid, -torch.inf), valid=valid
    )
    z = torch.stack(
        [
            F.kl_div(F.log_softmax(x[m] / temp, -1), F.softmax(g[m] / temp, -1), reduction="sum")
            * temp**2
            for x, g, m in zip(a, b, valid)
        ]
    )
    torch.testing.assert_close(y, z, rtol=4e-6, atol=1e-6)
    y.sum().backward()
    assert b.grad is None and a.grad.isfinite().all() and not a.grad[~valid].any()

    def p(v):
        return (v.masked_fill(~valid, -torch.inf) / temp).softmax(-1)

    torch.testing.assert_close(a.grad, temp * (p(a) - p(b)), rtol=1e-5, atol=2e-6)
    assert lesson.divergence(a, a).abs().max() == 0
    with pytest.raises((RuntimeError, ValueError)):
        lesson.divergence(a, b, valid=torch.zeros_like(valid))


def test_task_no_camera_bypass_and_real_updates():
    teacher = Painter().eval().requires_grad_(False)
    x = torch.rand(1, 168, 384)
    roles = torch.full((1, 168), GLYPH, dtype=torch.int64)
    roles[:, :144] = MASK
    x[:, :144] = 0
    sites = torch.arange(168)[None]
    digits = torch.zeros((1, 168, 3), dtype=torch.int64)
    valid = torch.ones_like(roles, dtype=torch.bool)
    task = Task(x, roles, sites, digits, torch.rand(1, 168, 256), valid, valid)
    net = lesson.make("shift", "paint")
    opt = lesson.setup(net, "paint", "cpu")
    with torch.no_grad():
        normal = net(x[..., 128:], roles, sites)
        x[..., :128] += 2
        assert torch.equal(normal, net(x[..., 128:], roles, sites))
        with pytest.raises(ValueError):
            net(x, roles, sites)
    before = net.field.eye[0].weight.detach().clone()
    metrics = lesson.update(
        net, opt, "paint", 5, 100, lambda _: lesson.paint(net, teacher, task), cuda=False
    )
    assert torch.isfinite(metrics).all()
    assert not torch.equal(before, net.field.eye[0].weight)
    assert all(x.grad is None for x in teacher.parameters())
    assert lesson.summary("paint", metrics, 1)["hidden"] == 288


def test_training_labels_and_transfer():
    torch.manual_seed(15)
    model = lesson.make("shift", "paint")
    small = lesson.make("shift", "find", model.state_dict())
    fixed = lesson.make("fixed", "paint")
    for a, b, c in zip(
        model.field.parameters(), small.field.parameters(), fixed.field.parameters(), strict=True
    ):
        assert torch.equal(a, b) and torch.equal(a, c)
    new = lesson.make("fresh", "find")
    assert torch.equal(small.ends[-1].weight, new.ends[-1].weight)
    opt = lesson.setup(small, "find", "cpu")
    teacher = Quoter("pages").eval().requires_grad_(False)
    keys = torch.randint(1, 12, (2, 31))
    page = Page(
        keys,
        torch.randint(0, 255, (2, 31, 18), dtype=torch.uint8),
        None,
        torch.tensor([[3, 10], [7, 19]]),
    )
    truths = torch.tensor([[3 * 96 + 3, -1], [9 * 96 + 1, 11 * 96 + 1]])
    bank = torch.rand(12, 384)
    old = small.field.blocks[0].mix.weight.clone()
    m = lesson.update(
        small,
        opt,
        "find",
        10,
        100,
        lambda _: lesson.find(small, teacher, page, truths, bank),
        cuda=False,
    )
    assert not torch.equal(old, small.field.blocks[0].mix.weight)
    assert torch.isfinite(m).all() and lesson.summary("find", m, 1)["requests"] == 2
    assert all(x.grad is None for x in teacher.parameters())
    with pytest.raises(ValueError):
        lesson.make("shift", "find")
    with pytest.raises(ValueError):
        lesson.make("fresh", "find", model.state_dict())


def test_rates():
    for n in (13575, 16384):
        assert lesson.step_size(round(n * 0.05), n) == 1
        assert lesson.step_size(n, n) == pytest.approx(0.1)
