"""Visual feature and conditional-choice invariants."""

from hashlib import sha256
from itertools import product
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch
from torch.nn import functional as F

from equisymbol import visual_features as net
from radial.ilm.line_boxes import Center
from radial.ilm.paper import BookInput
from radial.stream_folio import Glyph
from research.visual_features import learning as tr, train


def test_group():
    y = np.array([[3, -0.0], [0, 2], [3, 0.0], [2, -1], [0, 2]], dtype=np.float32)
    idx, keys = net.group(y)
    np.testing.assert_array_equal(idx, [0, 1, 3])
    np.testing.assert_array_equal(keys, [0, 1, 0, 2, 1])
    np.testing.assert_array_equal(y[idx][keys], y)
    with pytest.raises(ValueError):
        net.group([[np.nan]])


def test_views():
    z = torch.arange(12.0).reshape(4, 3)
    u = net.unit_keys(z, z.flip(0))
    torch.testing.assert_close(u.norm(dim=1), torch.ones(4))
    v = net.unit_keys(4 * z + 3, z.flip(0) * 2 + 4)
    torch.testing.assert_close(u, v)
    torch.testing.assert_close(u[:, :3], -u[:, 3:])
    with pytest.raises(ValueError):
        net.unit_keys(z, z * 0)


def test_groups_and_targets():
    a = np.array([[2, 3, 0], [2, 1, 4], [5, 2, 6]], dtype=np.int32)
    mapping = np.array([0, 1, 2, 2, 3, 4])
    ids, swap, cls, c = tr.batch_addresses(a, mapping)
    assert c == dict(classes=4, sites=7, singletons=2, moved=5)
    np.testing.assert_array_equal(ids, [[1, 2, 0], [3, 0, 4], [5, 6, 7]])
    np.testing.assert_array_equal(swap, [[3, 4, 0], [6, 0, 2], [5, 1, 7]])
    hidden = torch.arange(35.0).reshape(7, 5)
    v, cost = tr.centered(hidden, torch.as_tensor(cls), 6, block=2)
    # One site of the first class occurs at its mean only if the spacing is symmetric.
    for cid in np.unique(cls):
        j = np.flatnonzero(cls == cid)
        rows = hidden[j]
        target = F.normalize(rows - rows.mean(0), dim=-1)
        torch.testing.assert_close(v[j + 1].float(), target, atol=0.001, rtol=0)
    assert not v[0].any() and not v[[5, 7]].any()
    assert cost["total_square"] > cost["centered_square"]


def test_multiset_noise():
    # Different priors on the draw and true picture. The optimum log score is log p.
    p = torch.tensor([0.6, 0.1, 0.3], dtype=torch.float64)
    n = torch.tensor([0, 1, 7])
    bank = tr.Alternatives.build(torch.eye(3), torch.arange(3), n)
    q = bank.logq.double().exp()
    score = p.log().float().requires_grad_()
    obj = 0.0
    for i, j, k in product(range(3), repeat=3):
        val, _ = tr.sampled(
            score[None], torch.tensor([i]), bank, torch.tensor([j, k]), torch.tensor(1.0)
        )
        expected = (score[[i, j, k]] - q.float().log()[[i, j, k]]).log_softmax(0)[0].neg()
        torch.testing.assert_close(val[0], expected)
        obj = obj + p[i] * q[j] * q[k] * val[0]
    obj.backward()
    assert score.grad.abs().max() < 1.0e-6
    # Three appearances of the same picture remain three possible positions.
    v, _ = tr.sampled(
        torch.tensor([[0.3, 0.0, 0.0]]),
        torch.tensor([2]),
        bank,
        torch.tensor([2, 2]),
        torch.tensor(40.0),
    )
    assert abs(v.item() - np.log(3.0)) < 1.0e-6


@pytest.mark.parametrize("arm", net.ARMS)
def test_prediction_only_from_visible(arm):
    torch.manual_seed(52)
    s = tr.Student(arm)
    h = torch.randn(2, 8, net.SPAN, requires_grad=True)
    live = torch.ones(2, 8, dtype=torch.bool)
    live[1, -1] = False
    mask = torch.zeros_like(live)
    mask[:, 2:4] = True
    changed = h.detach().clone()
    changed[mask | ~live] = torch.randn_like(changed[mask | ~live]) * 50.0
    p = s.forecast(h, live, mask)
    q = s.forecast(changed, live, mask)
    torch.testing.assert_close(p[mask], q[mask], rtol=0, atol=0)
    p[mask].sum().backward()
    assert s.predict.mask.grad.norm() > 0
    if arm == "blocked":
        assert h.grad is None
    else:
        assert h.grad.abs().sum() > 0 and not torch.any(h.grad[mask | ~live])


def test_schedule():
    assert tr.rate(tr.STEPS // 20 - 1) == 0.002 and tr.rate(tr.STEPS - 1) == 0.0001
    assert tr.STEPS == 19800
    for i in (0, 1, 23):
        src, extra = train.schedule(i, 17124)
        assert src.shape == (825, 224) and extra.shape == (825, 32)
        np.testing.assert_equal(np.sort(src.ravel()), np.arange(184800))
        assert extra.min() >= 0 and extra.max() < 17124


def test_posterior_gate():
    t = Center(0, 0.99, 0.0, 1.0, 0.01)
    assert net.realize(t, 0, 0.999).slot is None
    assert net.realize(t, 15, 0.49999).slot is None
    assert net.realize(t, 15, 0.5).slot == 15
    assert net.realize(Center(0, 0.82, 1.0, 2.0, 0.9), 5, 0.8).slot == 0


def test_camera_and_checkpoint(tmp_path):
    torch.manual_seed(12)
    a = net.Camera().eval()
    field, base = a(torch.rand(2, 32, 416))
    assert field.shape == (2, 208, 4) and base.shape == (2, 208, 160)
    assert sum(x.numel() for x in a.parameters()) == 671813
    expected = a.key(base[:, 0])
    torch.testing.assert_close(expected.norm(dim=1), torch.ones(2))
    p = tmp_path / "c.safetensors"
    result = train.seal(a, p, dict(context="3" * 64, arm="joint"))
    assert sha256(p.read_bytes()).hexdigest() == result["weights"]
    copy = net.restore(p, result["weights"], "cpu")
    torch.testing.assert_close(copy.key(base[:, 0]), expected)
    with pytest.raises(ValueError):
        net.restore(p, "1" * 64, "cpu")
    with pytest.raises(ValueError, match="different reading space"):
        net.FeatureReader.load(SimpleNamespace(device="cpu", fit="2" * 64), p, result["weights"])


def test_batch_borders():
    bands = [
        SimpleNamespace(picture=Image.new("L", (w, 32), k + 1))
        for k, w in enumerate([3000, 32000, 640, 400])
    ]
    groups = list(net.pack(bands))
    assert [x for x, _ in groups] == [0, 1, 2]
    assert groups[-1][1].shape == (2, 32, 640)
    np.testing.assert_equal(groups[-1][1][1, :, 400:], 0)
    np.testing.assert_equal(groups[-1][1][1, :, :400], 4)


def test_returned_ink():
    class Sensor(net.Camera):
        def forward(self, x):
            # Center coordinates only. Give the nonblank column equal likelihood on all anchors.
            y, z = super().forward(x)
            y.zero_()
            y[..., 0] = -20
            y[..., 3] = -20
            y[:, 10, 0] = 20
            return y, z

    image = Image.new("RGB", (110, 105), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((17, 12, 77, 39), fill="black")
    draw.rectangle((28, 65, 87, 90), fill="#665522")
    keys = torch.ones(3, 256) / 16
    register = BookInput("trained").stream(" 水a").blind().cells
    space = net.Space(register, torch.zeros(3, 384), keys, torch.arange(3), torch.arange(3))
    eye = net.FeatureReader(Sensor().eval().requires_grad_(False), space, None)
    result = eye.read(image)
    assert len(result.hits) == 2 and all(h.slot is None for h in result.hits)
    assert result.original.cells == result.working.cells
    for row in result.original.doc.index:
        for j, box in enumerate(row["boxes"]):
            actual = result.original.cells[row["start"] + j]
            assert actual == Glyph.from_image(image.crop(box))
    with pytest.raises(ValueError):
        eye.read(image, match=True)


def test_real_mask_and_all_branches():
    torch.manual_seed(51)
    student = tr.Student("joint").train()
    x = torch.zeros(6, 32, 128, dtype=torch.uint8)
    labels = torch.arange(2, 8, dtype=torch.int32).roll(2)[None, :].expand(len(x), -1)
    positions = torch.tensor([[10.0 + j * 18.0, 14.0] for j in range(6)])[None].repeat(len(x), 1, 1)
    # The only changed columns lie entirely inside whole covered advances.
    x[:, :, 8:11] = 210
    idx = torch.arange(1, 25).view(4, -1)

    def generator():
        return torch.Generator().manual_seed(983)

    a, moved, _, mask = tr.damage(x, labels, positions, generator())
    assert mask[:4].any()
    for r, j in zip(*torch.where(mask), strict=True):
        at = int(moved[r, j])
        assert not a[r, :, at - 8 : at + 8].any()
    bank = tr.Alternatives.build(F.normalize(torch.randn(8, 256)), torch.arange(8), torch.arange(8))
    target = F.normalize(torch.randn(25, 256)).half()
    term, stats = tr.loss(student, (x, labels, positions), target, idx, bank, generator(), n_real=4)
    result = tr.report(stats, 1)
    assert result["observed"] + result["hidden"] == 36 and result["coverage"] == 24
    assert result["extras"] == 12 and result["forecast"] == result["aux_sites"] > 0
    term.backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in student.parameters())
