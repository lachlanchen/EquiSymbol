"""Resource-bounded training and re-entry tests with disposable weights."""

from copy import deepcopy
from hashlib import sha256
import pytest
import torch

from test_visual_language import files, system, glyphs  # noqa: F401
from equisymbol import context_writing as w
from radial.stream_visible_reply import GLYPH, TURN, PAD, SOURCE_PAD
from radial.ilm import small_pen


@pytest.mark.parametrize("arm", w.MODES)
def test_exact_start_and_nonzero_gradient(system, arm):  # noqa: F811
    k = system.writer.writer.model
    x = torch.randn(2, 16, 384)
    q = torch.tensor([[0] * 14 + [2, SOURCE_PAD], [0] * 8 + [4, 1] + [0] * 3 + [SOURCE_PAD] * 3])
    ref = k.encode(x, q)
    new = w.bind(deepcopy(k).train().requires_grad_(), system.context, arm)
    assert new.page.request.encoder is system.context.layer.encoder
    assert deepcopy(new.page).request.encoder is new.page.request.encoder
    assert sum(t.numel() for t in new.parameters()) == 4107678 + 65536
    assert not set(new.parameters()).intersection(system.context.layer.parameters())
    z = new.encode(x, q)
    for i, j in zip(ref, z, strict=True):
        assert torch.equal(i, j)
    grad = torch.randn_like(z.visible)
    (grad * z.visible).sum().backward()
    p = new.page.bridge.weight
    # The exact initial gradient is a residual-feature cross-moment. Verify
    # both its orientation and that padded positions contribute nothing.
    req = new.page.request
    tags = torch.where(q == 0, GLYPH, torch.where(q == SOURCE_PAD, PAD, TURN))
    selected = q != SOURCE_PAD
    feats = req(x, tags, selected)
    approx = grad[selected].T @ feats[selected]
    torch.testing.assert_close(p.grad, approx, rtol=1e-5, atol=1e-5)
    assert p.grad.abs().max() > 0 and new.page.local.skip.weight.grad.abs().max() > 0
    assert all(t.grad is None for t in system.context.layer.parameters())
    with torch.no_grad():
        p.add_(torch.eye(256))
    result = new.encode(x, q)
    assert torch.equal(z.visible[~selected], result.visible[~selected])
    torch.testing.assert_close(result.visible[selected], ref.visible[selected] + feats[selected])
    with pytest.raises(ValueError):
        w.bind(new, system.context, arm)


def test_counterfactual_neighbor(system):  # noqa: F811
    net = system.context.layer.encoder
    tags = torch.full((1, 12), GLYPH)
    visible = torch.ones_like(tags, dtype=torch.bool)
    x = torch.randn(1, 12, 384)
    y = x.clone()
    y[0, 1:9] *= -1
    a, b = (w.Request(net, name, system.context.fit) for name in w.MODES)
    assert torch.equal(a(x, tags, visible)[:, 9:], a(y, tags, visible)[:, 9:])
    assert not torch.equal(b(x, tags, visible)[:, 9:], b(y, tags, visible)[:, 9:])
    visible[0, 4:8] = False
    y = x.clone()
    y[0, 4:8] *= -1
    torch.testing.assert_close(b(x, tags, visible)[:, 8:], b(y, tags, visible)[:, 8:], rtol=0, atol=0)


def test_reentry(files, system, tmp_path):  # noqa: F811
    original = system.writer.writer.model
    holder = w.bind(deepcopy(original), system.context, "context")
    with torch.no_grad():
        holder.page.bridge.weight.normal_(std=0.02)
    data = w.pack(holder)
    digest = sha256(data).hexdigest()
    this = tmp_path / "pen.safetensors"
    this.write_bytes(data)
    me = w.ContextWriting.load(*files[:2], this, digest)
    info = me.inventory()
    assert info["total"] == 20732233 + 65536 and info["writer"] == w.PEN_SIZE
    assert info["learned_bytes"] == 4 * info["total"] and info["locked"]
    assert info["reader_weights"] == files[1] and info["writer_weights"] == digest
    net = me.writer.writer.model
    assert net.page.request.encoder is me.context.layer.encoder
    assert not any(t.requires_grad for t in net.parameters())
    for k, v in holder.state_dict().items():
        assert torch.equal(v, net.state_dict()[k])
    r = me.read("Name", glyphs())
    z = system.read("Name", glyphs())
    assert r.evidence == z.evidence
    a = me("Can you read this?", r.visual, maximum=5)
    b = me("Can you read this?", r.visual, maximum=5, pictures_only=True)
    assert a.visual == b.visual and a.reply.stop == b.reply.stop
    assert a.reply.trace["events"] == b.reply.trace["events"]
    with pytest.raises(ValueError, match="Mismatched"):
        w.restore(data, digest, me.context, "shape", None)
    with pytest.raises(ValueError, match="Unauthenticated"):
        w.restore(data[:-1], digest, me.context, "context", None)
    bad = deepcopy(me.context)
    bad.fit = "0" * 64
    with pytest.raises(ValueError, match="Mismatched"):
        w.restore(data, digest, bad, "context", None)
    assert holder.cfg == small_pen.SETTINGS


def test_pair_admission():
    from research.context_writing import train as tr
    from research.context_writing import engine as en

    s = tr.schedule()
    assert len(set(s)) == en.SPREAD and s[0] == 0 and s[-1] == 60279
    assert en.scale(en.STEPS) == pytest.approx(0.08)
    assert en.scale(1809) == pytest.approx(1)
    assert en.scale(0 + 1) * 1809 == pytest.approx(1)
    with pytest.raises(ValueError):
        en.scale(en.STEPS + 1)
    arms = {k: dict(start_identical=True, updates=en.SPREAD, projection=en.QUALIFY - 1) for k in en.ARMS}
    assert tr.admit(arms)
    arms["context"]["projection"] += 1
    assert not tr.admit(arms)
    assert not tr.admit({"shape": arms["shape"]})


@pytest.mark.parametrize("arm", w.MODES)
def test_training_update(system, arm, tmp_path):  # noqa: F811
    from research.context_writing import train as tr
    from research.context_writing import engine as en
    from radial import stream_visible_reply as model
    from research.glyph_law.student import engine as initial

    writer = w.bind(deepcopy(system.writer.writer.model).train().requires_grad_(), system.context, arm)
    learner = en.optimizer(writer)
    assert {item["kind"] for item in learner.param_groups} == set(en.PEAKS)
    x = torch.rand(3, 12, 384)
    x[..., 128:] = torch.round(x[..., 128:] * 255) / 255
    roles = torch.zeros(3, 12, dtype=torch.long)
    gate = torch.tensor([[model.DRAW, model.LIFT, model.HALT]] * 3)
    first = torch.tensor([[0, 2, 0]] * 3)
    last = torch.tensor([[0, 5, 0]] * 3)
    labels = torch.tensor([11, 605, 27982])
    ink = writer.paint.bank[labels][:, None].repeat(1, 3, 1)
    history = initial.learn.history(initial.learn.as_bytes(x[..., 128:]), ink, gate, first, last)
    batch = initial.learn.Input(x, roles, history, gate, ink.float() / 255, None, first, last)
    loss = initial.old.categorical(writer, batch, torch.tensor([0, 3, 6]), labels)
    (loss / 9).backward()
    assert torch.isfinite(loss)
    assert all(t.grad is not None for t in writer.parameters())
    learner.step()
    assert writer.page.bridge.weight.norm() > 0
    answer = tr.old.save(writer, learner, tmp_path, dict(arm=arm), dict(done=1, curve=[dict(step=1)]))
    previous = writer.page.bridge.weight.detach().clone()
    with torch.no_grad():
        writer.page.bridge.weight.zero_()
    restored = tr.old.restore(writer, learner, tmp_path, dict(arm=arm), answer)
    assert restored["done"] == 1
    assert torch.equal(writer.page.bridge.weight, previous)
