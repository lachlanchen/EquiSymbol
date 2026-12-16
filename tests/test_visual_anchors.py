"""Check the switch from unknown ink to a current question picture."""

from hashlib import sha256

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch

from equisymbol import visual_anchors as va
from equisymbol.answering import AnswerPipeline
from equisymbol.anchor_reader import AnchorReader
from equisymbol.answer_prediction import AnswerPredictor, Reader
from research.visual_anchors import objective as loss, train
from research.answer_transfer.printer import Typesetter
from radial.stream_folio import Folio, Glyph


def fixture():
    torch.manual_seed(81)
    camera = va.Camera().to(memory_format=torch.channels_last)
    # Set nonzero running statistics so the unprinted test anchor has a direction.
    with torch.no_grad():
        camera.encode(torch.rand(12, 256))
    camera.eval().requires_grad_(False)
    return va.QuestionCamera(camera, compiled=False)


def draw(which):
    im = Image.new("RGBA", (22, 22), "white")
    brush = ImageDraw.Draw(im)
    if which == 0:
        brush.rectangle((5, 6, 12, 17), fill="black")
    if which == 1:
        brush.ellipse((1, 1, 14, 12), outline="black", width=2)
    return Glyph.from_image(im, text="a" if which == 0 else "z")


def test_size_and_restore(tmp_path):
    assert train.bindings(train.PROTOCOL)["seed"] == train.original.SEED
    model = fixture()
    info = train.package(model.net, tmp_path / "camera")
    assert sha256((tmp_path / "camera").read_bytes()).hexdigest() == info["weights"]
    again = va.QuestionCamera.load(tmp_path / "camera", checksum=info["weights"], compiled=False)
    assert info["parameters"] == 18870 and info["buffers"] == 650
    assert sum(p.numel() for p in AnswerPredictor().parameters()) + 18870 + 650 <= 405661
    x = torch.rand((2, 32, 112))
    old = model.net(x)
    new = again.net(x)
    assert old[0].shape == (2, 56, 4)
    assert all(torch.equal(a, b) for a, b in zip(new, old, strict=True))
    with pytest.raises(ValueError):
        va.QuestionCamera.load(tmp_path / "camera", checksum="wrong", compiled=False)
    with pytest.raises(ValueError):
        model.net(torch.rand(1, 32, 9))
    with pytest.raises(ValueError):
        va.QuestionCamera(va.Camera())


def test_alignment_keeps_entry_order_unknowns_and_ink():
    model = fixture()
    q = Folio((draw(1), draw(0), draw(0), draw(2)))
    net = model.net
    choices = net.encode(torch.as_tensor(model.sensor([draw(0), draw(2)]), dtype=torch.float32) / 255.0)
    # First query case in the reference order is retained even with duplicates.
    keys = torch.cat((choices, -choices[:1]))
    original = va._packed(tuple(draw(1).anonymous() for _ in range(3)))
    scan = va.Scan(original, keys, (False, True, False))
    report = model.match(scan, q)
    assert report.assignment == (1, 3, None)
    assert report.working.cells == (draw(0).anonymous(), draw(2).anonymous(), draw(1).anonymous())
    assert report.original.cells == original.cells and report.scene().original is original
    assert report.confidence[0] > 0.99 and report.confidence[-1] < 0.1
    assert all(g.text is None for g in report.working.cells)
    assert model.match(scan, None).working is original
    assert not any(v is not None for v in model.match(scan, None).assignment)
    with pytest.raises(ValueError):
        model.match(scan, "raw string")


def test_physical_addresses_are_reversible():
    lens = fixture()

    # A fixed center map is only a unit-test fixture. All learned paths are used
    # for the production images, where blank or overlong reads count as misses.
    def centers(module, inputs, result):
        field, states = result
        field = torch.zeros_like(field)
        field[..., 0] = -8
        field[:, 8:-5:10, 0] = 8
        return field, states

    screen, _ = Typesetter("en").print(("purple forest. " * 16).strip())
    handle = lens.net.register_forward_hook(centers)
    scan = lens.locate(screen)
    handle.remove()
    boxes = [r for s in scan.original.doc.index for r in s["boxes"]]
    assert len(boxes) == len(scan.original) > 40
    assert [Glyph.from_image(screen.crop(b)) for b in boxes] == list(scan.original.cells)
    net = Reader(AnswerPredictor().eval().requires_grad_(False), arm="predict", compiled=False)
    pipe = AnswerPipeline(net)
    q = Folio((draw(0), draw(2), draw(1)))
    reading = AnchorReader(net, lens)
    for mode in ("aligned", "erased"):
        res = reading.read(q, scan, mode=mode)
        assert res.status == "quoted"
        check = q if mode == "aligned" else None
        assert res.source.working.cells == lens.match(scan, check).working.cells
    assert reading.attach(q, scan).original is scan.original
    with pytest.raises(ValueError):
        reading.scan(q)
    assert reading.read("What?", scan).status == "quoted"
    for mode, control in [("aligned", q), ("aligned", None), ("erased", None)]:
        view = lens.match(scan, control).scene()
        answer = pipe.read(q, view, mode=mode)
        assert answer.status == "quoted"
        left = answer.reply.origin[0]["position"]
        assert answer.evidence.cells == scan.original.cells[left : left + len(answer.visual)]
    with pytest.raises(ValueError):
        lens.locate(Image.new("RGB", (18, 33), "white"))


def test_predictive_target_stops_gradient_when_site_is_hidden():
    keys = torch.eye(3, requires_grad=True)
    clean = torch.randn(3, 3, requires_grad=True)
    logits = keys @ clean.T
    valid = torch.tensor([True, True, False])
    ids = torch.tensor([1, 2, 0])
    binary, ranking, hidden = loss.joint_loss(logits, keys, clean, ids, valid)
    dx, dt = torch.autograd.grad(hidden, [keys, clean], retain_graph=True, allow_unused=True)
    assert torch.equal(dx[:2], torch.zeros(2, 3)) and dt is None
    torch.testing.assert_close(dx[-1], -clean[0])
    (binary + ranking).backward()
    assert clean.grad.norm() > 0 and keys.grad[2].norm() == 0


def test_complete_criterion_and_visible_glyph_loss():
    model = va.Camera()
    rng = torch.Generator().manual_seed(867)
    n = 7
    images = torch.randint(0, 256, (n, 32, 104), dtype=torch.uint8, generator=rng)
    ids = torch.randint(2, 12, (n, 7), generator=rng)
    ids[:, -1] = 0
    ids[0, 0] = 1
    positions = torch.zeros(n, 7, 2)
    positions[:, :-1, 0] = torch.arange(10, 99, 15)
    positions[:, :-1, 1] = 14
    templates = torch.rand(11, 256, generator=rng)
    err, stats = loss.criterion(model, (images, ids, positions), rng, templates)
    counts = loss.report(stats, 1)
    assert np.isfinite(counts["loss"]) and counts["hidden"] > 0
    assert counts["shown"] + counts["hidden"] == 42
    err.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.key.weight.grad.norm() > 0 and model.anchor[-1].weight.grad.norm() > 0
