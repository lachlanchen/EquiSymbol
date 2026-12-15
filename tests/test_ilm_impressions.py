"""Small CPU counterfactuals for the cross-impression experiment."""

from hashlib import sha256
import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch
from safetensors.torch import save

from radial.ilm.impressions import mask, normalize
from radial.ilm.language import Input
from radial.ilm import mark_encoder as enc, mark_learning as fit
from radial.stream_folio import Glyph
from research import train_ilm_impressions as run


def shape(k):
    page = Image.new("RGBA", (45, 49), (255, 210, 20, 0))
    if k >= 0:
        pen = ImageDraw.Draw(page)
        pen.line((11, 5, 11, 40), width=3, fill="black")
        pen.line((3, 10 + 13 * k, 34, 10 + 13 * k), width=5, fill="black")
    return Glyph.from_image(page, box=(30, 15, 75, 64), line=2)


def fixture():
    torch.manual_seed(7)
    obj = fit.Course()
    bank = torch.randint(256, (7, 4, 32, 32), dtype=torch.uint8)
    ids = torch.arange(5)
    group = fit.sample(bank, ids, ids % 4, torch.Generator().manual_seed(123))
    return obj, group


def test_schedule():
    sizes = np.array([3, 1, 4, 2, 5, 1, 3, 4])
    a, b, p = fit.schedule(sizes, 123, steps=48, batch=7)
    assert all(len(set(j)) == 7 for j in a)
    assert (b < sizes[a]).all() and ((b > 0) == (sizes[a] > 1)).all()
    assert p == fit.schedule(sizes, 123, steps=48, batch=7)[-1]
    assert p != fit.schedule(sizes, 124, steps=48, batch=7)[-1]
    assert fit.rate(fit.WARM) == fit.PEAK
    assert fit.rate(fit.STEPS) == pytest.approx(fit.PEAK * fit.MIN_RATE)
    with pytest.raises(ValueError):
        fit.schedule(sizes, 42, steps=2, batch=9)


def test_occlusion_and_other_rows():
    obj, (_, photo, sites, holes) = fixture()
    assert (sites.sum((1, 2)) == 4).all()
    assert (holes.sum((1, 2)) == 256).all()
    assert torch.equal(holes.view(-1, 4, 8, 4, 8).all((2, 4)), sites)
    base = obj.net.field(photo, holes)
    duplicate = photo.clone()
    duplicate[holes] = 1000.0
    duplicate[1:] = torch.randn_like(duplicate[1:])
    assert torch.equal(base[:1], obj.net.field(duplicate, holes)[:1])
    assert not torch.equal(base[1:], obj.net.field(duplicate, holes)[1:])
    whole = obj.net(photo)
    assert torch.allclose(whole[0], obj.net(photo[:1])[0], atol=1e-6)


def test_gradient_isolation_and_moving_average():
    obj, row = fixture()
    ref, query, _, _ = row
    z = obj.net(torch.cat([query, ref]))
    x = enc.code_scores(*z.chunk(2))
    loss = -(x.log_softmax(1).diag().mean() + x.log_softmax(0).diag().mean()) / 2
    w = obj.net.stem[0][0].weight
    t = obj.teacher[0][0].weight
    expected = torch.autograd.grad(loss, w)[0]
    blocked, bc = obj("detached", *row)
    blocked.backward()
    assert torch.allclose(w.grad, expected, rtol=1e-4, atol=2e-6)
    assert obj.head[1].weight.grad.norm() > 0
    obj.zero_grad(set_to_none=True)
    true, tc = obj("predict", *row)
    true.backward()
    assert torch.equal(tc, bc)
    assert (w.grad - expected).abs().max() > 1e-5
    assert not t.requires_grad and t.grad is None
    previous = t.clone()
    with torch.no_grad():
        w.add_(1)
    obj.follow()
    torch.testing.assert_close(t, previous + (1 - fit.DECAY))


def test_wrong_reference_and_detachment():
    x = torch.eye(4)[:, :, None, None].expand(4, 4, 4, 4).requires_grad_()
    y = x.detach().clone().requires_grad_()
    sites, _ = fit.square(torch.zeros(4), torch.ones(4))
    for arm, expected in (("predict", 0), ("moved", 1), ("detached", 0)):
        loss = fit.auxiliary(arm, torch.nn.Identity(), x, y, sites)
        assert float(loss.detach()) == expected
        if arm == "moved":
            loss.backward()
            assert y.grad is None
            assert (x.grad.abs().sum(1) > 0).equal(sites)
            assert x.grad[0, 3, 0, 1] < 0 and x.grad[0, 1, 0, 1] == 0
        elif arm == "detached":
            assert not loss.requires_grad


def test_roundtrip(tmp_path):
    obj, row = fixture()
    opt = torch.optim.AdamW([*obj.net.parameters(), *obj.head.parameters()])
    before = run.digest(obj.net)
    for step, arm in enumerate(fit.ARMS, 1):
        stats = run.optimize(obj, arm, opt, row, step, False)
        assert len(stats) == len(run.METRICS) and torch.isfinite(stats).all()
    buf = save(run.state(obj.net))
    assert run.digest(obj.net) == sha256(buf).hexdigest() != before
    path = tmp_path / "net.safetensors"
    path.write_bytes(buf)
    restored = enc.load_encoder(path, run.digest(obj.net))
    assert run.digest(restored) == run.digest(obj.net)
    assert torch.equal(obj.net(row[0]), restored(row[0]))
    with pytest.raises(ValueError):
        enc.load_encoder(path, before)


def test_original_coordinates_and_ties():
    v = Input()
    empty, a, b = map(shape, (-1, 0, 1))
    assert mask(empty) is None and mask(a) != mask(b)
    tape = v.stream(empty, a, b, a)
    model = enc.Encoder().eval()
    bank = enc.Gallery(model, tape)
    assert bank.positions == (1, 2, 3)
    choice = bank.match(v.stream(a))
    assert choice.position == 1 and abs(choice.cosine - choice.runner_up) < 1e-6
    selected = choice.reply(tape)
    assert selected.visual.cells[0].rgba == a.rgba and selected.visual.cells[0].box is None
    assert selected.origin == ({"position": 1, "part": 1, "cell": 0},)
    assert selected.copy.apply(tape).origin == selected.origin
    assert choice.reply(tape.blind()).visual.cells[0].rgba == a.rgba
    assert bank.match(v.stream(empty)) is None
    assert bank.match(v.stream(b)).position == 2
    assert enc.Gallery(model, v.stream(a)).match(v.stream(b)).runner_up is None
    with pytest.raises(ValueError):
        choice.reply(v.stream(b))
    with pytest.raises(ValueError):
        bank.match(tape)
    with pytest.raises(ValueError):
        enc.Gallery(model, v.stream(empty))
    assert normalize(Image.new("L", (2, 2), 255)) is None


def test_equivalent_surfaces_ignore_projection():
    example = Input().stream("ABC")
    net = enc.Encoder().eval()
    bank = enc.Gallery(net, example.blind())
    assert torch.equal(bank.codes, enc.Gallery(net, example).codes)
    r = bank.match(Input().stream(example.cells[1]))
    assert r.position == 1
    assert r.reply(example).projection.text == "B"
    assert r.reply(example.blind()).projection.holes


def test_page_coordinates_retained_only_as_provenance():
    page = Image.new("RGB", (224, 80), "white")
    for i in range(3):
        g = shape(i).original()
        page.paste(g, (6 + 72 * i, 12), g.getchannel("A"))
    tape = Input().stream(page)
    assert tape.doc.index[0]["kind"] == "image"
    r = enc.Gallery(enc.Encoder().eval(), tape).match(Input().stream(tape.cells[0]))
    assert r.position == 0
    selection = r.reply(tape)
    assert selection.origin[0]["box"] == tape.doc.index[0]["boxes"][0]
    assert selection.visual.cells[0].rgba == tape.cells[0].rgba
    assert "box" not in r.reply(tape.blind()).origin[0]
