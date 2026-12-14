"""Visibility, counted weights and weight sharing before either empirical run."""

from __future__ import annotations

import pytest
import torch

from radial.stream_cursive import Cursive, Sheet, SEED, PHASES, BUDGET
from radial import stream_visible_reply as old, stream_visible_steps as steps
from radial.stream_glance import Field
from radial.stream_visual_encoder import Names
from research import stream_cursive_lesson as lesson


def problem():
    torch.manual_seed(401)
    x = torch.randint(256, (2, 16, 384)).float() / 255
    code = torch.tensor([[1] + [0] * 12 + [2] + [16] * 2, [1] + [0] * 8 + [3] + [0] * 3 + [2, 16, 16]])
    events = torch.tensor([[0, 1, 0, 2, 5], [3, 1, 4, 0, 2]])
    clean = torch.randint(256, (2, 5, 256), dtype=torch.uint8)
    label = torch.randint(64, (2, 5, 3))
    a = torch.tensor([[0, 3, 0, 0, 0], [0, 7, 0, 0, 0]])
    b = torch.tensor([[0, 6, 0, 0, 0], [0, 8, 0, 0, 0]])
    history = old.display((x[:, :, 128:] * 255).byte(), clean, events, a, b).shift()
    return lesson.ordinary.Input(x, code, history, events, clean.float() / 255, label, a, b)


def create(arm):
    torch.manual_seed(SEED)
    return Cursive(arm)


def test_course_and_budget():
    tied = create("tied")
    separate = create("separate")
    assert sum(p.numel() for p in tied.parameters()) == tied.sizes()["total"] == 537019 <= BUDGET
    assert (
        sum(p.numel() for p in separate.parameters()) == separate.sizes()["total"] == 537019 + 96 * 256
    )
    assert torch.equal(separate.inverse, tied.page.eye[0].weight)
    assert tied.page.cs.size(2) == 1025
    assert "page.cs" not in tied.state_dict()
    for key, v in tied.state_dict().items():
        assert torch.equal(v, separate.state_dict()[key])


def test_two_paths_add():
    batch = problem()
    writer = create("tied")
    control = create("separate")
    names = Names().eval().requires_grad_(False)
    costs = []
    for net in (writer, control):
        loss, reports = lesson.objective(net, names, batch)
        assert loss > 0 and reports.numel() == len(lesson.NAMES)
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
        costs.append((loss.detach(), reports))
    assert all(torch.equal(x, y) for x, y in zip(*costs, strict=True))
    grads = dict(control.named_parameters())
    for name, v in writer.named_parameters():
        expected = grads[name].grad
        if name == "page.eye.0.weight":
            assert control.inverse.grad.norm() > 0
            expected = expected + control.inverse.grad
        torch.testing.assert_close(v.grad, expected, rtol=1.0e-5, atol=1.0e-6)


def test_detached_auxiliary():
    batch = problem()
    net = create("separate")
    raw = net(batch.pixels, batch.roles, batch.history, batch.first, batch.ink)
    ink = raw[1]
    assert ((ink * 255).round() == ink * 255).all()
    loss = raw[-1].mean() + raw[-2].mean()
    loss.backward()
    assert net.inverse.grad is None and net.stroke[0].weight.grad is None
    assert net.page.eye[0].weight.grad.norm() > 0
    assert net.readout[1].weight.grad.norm() > 0


def test_optical_only():
    b = problem()
    net = create("tied").eval()
    x = b.pixels
    a = net.encode(x, b.roles)
    modified = x.clone()
    modified[:, :, :128] = float("nan")
    changed = net.encode(modified, b.roles)
    compact = net.encode(x[:, :, 128:], b.roles)
    for v, w, u in zip(a, changed, compact, strict=True):
        assert torch.equal(v, w) and torch.equal(w, u)
    with pytest.raises(ValueError):
        net.encode(x[:, :, :128], b.roles)
    stamp = old.Canvas(b.history.ink.clone(), b.history.event, b.history.width)
    original = net.feedback(stamp)
    stamp.ink[0, 1] = 0
    assert not torch.equal(original, net.feedback(stamp))


def test_monolithic_and_depth_cache():
    b = problem()
    net = create("tied").eval()
    page = net.encode(b.pixels, b.roles)
    states, _ = net.decode(page, b.history)
    kv = None
    for k in range(states.size(1)):
        part, kv = net.decode(page, b.history.at(k), past=kv, cache=True)
        torch.testing.assert_close(part, states[:, k : k + 1], rtol=2e-5, atol=5e-6)
        assert len(kv) == PHASES and kv[-1][0].size(2) == k + 1
        assert not torch.equal(kv[0][0], kv[-1][0])
    with pytest.raises(ValueError):
        net.decode(page, b.history.at(0), past=kv[:-1], cache=True)


def test_unchanged_legacy_batch_tallies():
    batch = problem()
    writer = create("tied")
    names = Names().eval().requires_grad_(False)
    loss, params = lesson.objective(writer, names, batch)
    base, control = lesson.ordinary.objective(writer, names, batch)
    torch.testing.assert_close(control, params[: len(control)])
    torch.testing.assert_close(loss, base + lesson.AUX * (params[-3] + params[-2]).float())
    first = lesson.summary(params)
    assert first["observations"]["examples"] == 2
    empty = batch.event.clone()
    empty[1, :] = old.IGNORE
    _, a = lesson.objective(writer, names, batch._replace(event=empty))
    assert a[lesson.NAMES.index("examples")] == 1
    assert a[lesson.NAMES.index("new_complete")] <= 1


def test_identical_small_page():
    torch.manual_seed(413)
    new = Sheet()
    oldpage = Field("shift")
    oldpage.load_state_dict(new.state_dict(), strict=True)
    x = torch.rand(2, 512, 256)
    tags = torch.randint(0, 4, (2, 512))
    live = tags != old.PAD
    aux = torch.rand(2, 512, 32)
    assert torch.equal(new(x, tags, aux, live), oldpage(x, tags, aux, live))
    with torch.inference_mode():
        assert new(
            x.repeat(1, 8, 1), tags.repeat(1, 8), aux.repeat(1, 8, 1), live.repeat(1, 8)
        ).shape == (2, 4096, 64)


def test_frozen_return_code_no_classifier():
    net = create("tied").eval().requires_grad_(False)
    b = problem()
    a = steps.predict(net, b.pixels, b.roles, maximum=8)
    for p in net.readout.parameters():
        p.fill_(float("nan"))
    z = steps.predict(net, b.pixels, b.roles, maximum=8)
    assert a == z
