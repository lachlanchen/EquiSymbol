"""Integrity tests for the visual trunk, identical-picture intervention and deployment."""

from hashlib import sha256
from unittest.mock import patch
import numpy as np
import pytest
from safetensors.torch import save_file
import torch

from equisymbol import context_reader as module
from radial.stream_folio import Folio, Glyph
from radial.stream_image_pointer import INTERVAL, Page
from radial.stream_scalar import modes
from radial.stream_visual_encoder import Painter, GLYPH, MASK
from research.glyph_context import train, learning as method


def context_batch():
    n, t = 2, 20
    torch.manual_seed(39)
    col = torch.arange(t).expand(n, -1)
    valid = col < 17
    sources = (1 + (col % 3)).masked_fill(~valid, 0).int()
    page = Page(
        sources, torch.zeros(n, t, 18, dtype=torch.uint8), None, torch.tensor([[4, 13], [4, 13]])
    )
    bank = torch.randn(5, 384).half()
    bank[0] = 0
    gold = torch.tensor([[4 * INTERVAL, 9 * INTERVAL + 1]]).expand(n, -1).clone()
    codes = torch.randint(-100, 100, (n, t, 64), dtype=torch.int8)
    classes = col % 3 + 3 * (col >= 4)
    shift = col.clone()
    for group in range(6):
        ix = ((classes[0] == group) & valid[0]).nonzero(as_tuple=True)[0]
        shift[:, ix] = ix.roll(len(ix) // 2)
    return (page, bank, gold, True), (codes, classes, shift, valid)


def test_context_partitions():
    batch, sketches = context_batch()
    z = torch.randn(2, 20, 32, requires_grad=True)
    mask = torch.zeros(2, 20, dtype=torch.bool)
    baseline, _ = method.disagreement(z, sketches, "direct", mask)
    other = sketches[1].unsqueeze(-1).expand_as(z)
    # Image and field offsets cancel exactly in real arithmetic.
    same, _ = method.disagreement(z + other, sketches, "shared", mask)
    torch.testing.assert_close(baseline, same)
    shifted, _ = method.disagreement(z, sketches, "shifted", mask)
    assert abs(shifted - baseline) > 1.0e-4
    shifted.backward()
    assert z.grad[:, :17].count_nonzero() > 0 and not z.grad[:, 17:].count_nonzero()


def test_training_calls():
    bank = method.Targets(
        np.array(
            [(0, 4, 0, 4, 0, 17, 4, 1, 2), (1, 2, 4, 4, 17, 17, 4, 1, 2)], dtype=method.ad.index.DTYPE
        ),
        torch.zeros(34, 64, dtype=torch.int8),
        torch.zeros(34, dtype=torch.int16),
        torch.zeros(34, dtype=torch.int16),
        "cpu",
    )
    batch, sketches = context_batch()
    x = bank.gather("cmrc", np.array([2]), batch[0])
    assert int(x[-1].sum()) == 34
    for arm in module.ARMS:
        net, opt = method.initialize(arm, "cpu")
        assert sum(p.numel() for p in net.predictor.parameters()) == 74528
        before = net.model.encoder.layers[1].qkv.weight.detach().clone()
        head = net.predictor[-1].weight.detach().clone()
        rate = method.update(net, opt, 1, 256, read=(batch, sketches))
        rec = train.describe(arm, rate, 1, 1)
        assert rec["paired"] == 1 and rec["cells"] == 34 and rec["repeated"] > 0
        assert not torch.equal(before, net.model.encoder.layers[1].qkv.weight)
        # Even the unused branch receives AdamW decay on a zero gradient.
        assert torch.equal(head, net.predictor[-1].weight) is False
        assert bool(net.predictor[-1].weight.grad.count_nonzero()) == (arm != "direct")
        del net, opt


def test_teacher_and_drawing():
    photo = Painter().requires_grad_(False).eval()
    net, opt = method.initialize("pretrain", "cpu", teacher=photo)
    assert net.model.inventory() == dict(
        trunk=13147520, camera=908352, drawing=262912, spelling=460117, selection=1598434
    )
    for i, j in enumerate(module.TEACHER_LAYERS):
        assert train.io.signature(net.model.encoder.layers[i]) == train.io.signature(
            photo.context.layers[j]
        )
    assert len(net.model.encoder.layers) == 4
    n, t, m = 2, 176, 168
    roles = torch.full((n, t), GLYPH, dtype=torch.long)
    roles[:, :144] = MASK
    task = method.restoration.Task(
        torch.randn(n, t, 384),
        roles,
        torch.arange(m).expand(n, -1),
        torch.zeros(n, m, 3, dtype=torch.long),
        torch.rand(n, m, 256),
        torch.ones(n, m, dtype=torch.bool),
        torch.ones(n, m, dtype=torch.bool),
    )
    summary = method.update(net, opt, 1, 1024, practice=lambda _: task, mentor=photo)
    report = train.describe("pretrain", summary, 1, 1)
    assert report["restoration"]["hidden"]["n"] == n * 144 * 2
    assert report["restoration"]["latent_distance"] > 0
    assert train.io.signature(net.model.names) == train.io.signature(photo.names)
    assert train.io.signature(net.model.encoder.layers[0]) != train.io.signature(photo.context.layers[0])


def test_reader_can_neither_see_holes_nor_spell_from_states(tmp_path):
    weight = tmp_path / "net.safetensors"
    save_file(module.ContextReader().state_dict(), str(weight))
    digest = sha256(weight.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        module.Reader.load(weight, arm="shared", checksum="0" * 64)
    # A deterministic optical fixture isolates the public measurement path.
    eye = torch.nn.Linear(1, module.EYE, bias=False).eval().requires_grad_(False)
    with patch.object(module, "camera", return_value=eye):
        reader = module.Reader.load(weight, arm="shared", checksum=digest)

    def make(tag):
        return Glyph(8, 8, bytes([tag] * 3 + [255]) * 64, text=chr(65 + tag % 26))

    measurements = []

    def observe(eye, cells):
        measurements.append(tuple(g.rgba[0] for g in cells))
        return torch.rand(len(cells), 384, generator=torch.Generator().manual_seed(15))

    with patch.object(module, "optical", side_effect=observe):
        first = reader.complete(Folio(tuple(map(make, [20, 3, 50, 1, 60]))), [3, 1])
        second = reader.complete(Folio(tuple(map(make, [20, 2, 50, 4, 60]))), [3, 1])
        assert measurements == [(20, 50, 60)] * 2 and first == second
        with pytest.raises(ValueError):
            reader.complete(first.original, [1, 1])
    x = torch.tensor([[255 - b for b in g.rgba[::4]] for g in first.original.cells])
    predicted, lp = modes(reader.layer.names(x.float() / 255))
    assert [list(v) for v in first.digits] == predicted.tolist() and list(first.logp) == lp.tolist()


def test_clock():
    assert train.limits(0.1, 0.05)["pretrain"] == 32768
    assert train.limits(0.25, 0.03)["pretrain"] == 16384
    assert train.limits(0.4, 0.02)["pretrain"] == 8192
    with pytest.raises(ArithmeticError):
        train.limits(1, 0.03)
    with pytest.raises(ArithmeticError):
        train.limits(0.02, 0.75)


def test_transfer_reference_counts_and_cost():
    from research.glyph_context import transfer as run, transfer_grade as score, transfer_time as clock

    def fixture(i, domain):
        # Test perfect correlation and paired draws. Positions on a quotation have
        # no equivalent in a stopped generator so must be absent from its record.
        hits = [bool((i + j) % 2) for j in range(2)]
        quotes = [dict(exact=x, strict=x, sites=[j], slot=j, failed=None) for j, x in enumerate(hits)]
        replies = [dict(exact=x, slot=j) for j, x in enumerate(hits)]
        glyph = {k: quotes for k in (*run.NAMES, "shared-erased", "predict", "pages")}
        image = {**glyph, **{"qwen-" + k: replies for k in score.CONTROL}}
        return dict(key=domain, id=str(i), timed=[i < 8] * 2, glyph=glyph, image=image)

    rows = [fixture(i, k) for k in score.sources.COLLECTIONS for i in range(64)]
    for name, sensor in (("image", 247220), ("glyph", 0)):
        stats = score.statistics(rows, name, reps=20)
        assert stats["macro"]["shared"] == 0.5
        assert stats["parameters"]["model"] == module.PARAMETERS + sensor
        assert stats["comparisons"]["pages"]["interval"] == [0, 0]
        if sensor:
            assert stats["comparisons"]["qwen-image"]["interval"] == [0, 0]
            for group in stats["collections"].values():
                assert "all_cells" not in group["arms"]["qwen-image"]
    cases = [
        dict(sweep=i, i=j, failed=None if j else "width", ns=1000, correct=bool(j % 2))
        for i in range(3)
        for j in range(64)
    ]
    result = clock.summary(cases)
    assert result["failures"] == 3 and result["timed_correct"] == 32 and result["calls"] == 192
    assert result["total_seconds"] == 0.000192
    with pytest.raises(AssertionError):
        clock.summary(cases[1:])
