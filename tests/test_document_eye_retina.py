from PIL import Image
import numpy as np
import pytest
import torch
from equisymbol.document_eye import retina as r
from research.document_eye import calibrate, correspond, fit, atlas, patches


def test_unseen_cell_kept():
    question = dict(
        document=["▁水", "a山", " ", "⛄"],
        labels=["O", "B-ans", "I-ans", "E-ans"],
        document_bbox=[
            [4, 24, 8, 28],
            [35, 65, 8, 28],
            [65, 80, 8, 28],
            [9, 30, 60, 80],
        ],
    )
    known = {"水": 0, "a": 1, "山": 12}
    z = atlas.sites(known, question)
    assert z.tolist() == [
        [14, 18, 20, 20, 0, 0],
        [40, 18, 10, 20, 1, 1],
        [55, 18, 20, 20, 12, 1],
        [19.5, 70, 21, 20, -1, 1],
    ]
    image = Image.new("L", (100, 120), 128)
    patch, boxes = patches.crop(np.random.default_rng(4), image, z, 0)
    assert len(patch) == atlas.HEIGHT * atlas.WIDTH and patch[-1] == 255
    assert np.array_equal(boxes[:4], z[:, :5])


def test_crop_order_and_bounds():
    boxes = np.array(
        [
            [60, 18, 24, 19],
            [36, 17, 15, 16],
            [12, 19, 21, 22],
            [1, 52, 18, 21],
            [77, 48, 22, 15],
        ],
        np.float32,
    )
    page = Image.fromarray(
        np.random.default_rng(2).integers(256, size=(58, 86, 3), dtype="uint8")
    )
    s = r.Sites(boxes, np.ones(5, dtype=np.float32))
    accepted = s.ordered(0.25)
    np.testing.assert_equal(accepted.xywh, boxes[[2, 1, 0, 3, 4]])
    assert not len(s.ordered(2).xywh)
    keep = r.pixels(page, accepted.xywh)
    frames = r.frames(accepted.xywh, page.size)
    assert frames[-2, 0] == 0 and frames[-1, 2] == 86 and frames[-2, 3] == 58
    for tile, (x, y, u, v) in zip(keep, frames, strict=True):
        np.testing.assert_equal(np.asarray(tile), np.asarray(page)[y:v, x:u])


class Locator(torch.nn.Module):
    def forward(self, x):
        logits = (128 - x[:, 2::4, 2::4].float()) / 10
        return torch.cat([logits[:, :, :, None], x.new_zeros((*logits.shape, 4))], -1)


def test_seams_and_extremes():
    y = torch.full((193, 259), 255, dtype=torch.uint8)
    y[2, 2] = y[30, 62] = y[62, 130] = y[66, 62] = y[190, 254] = 0
    net = Locator()
    a = r.locate(net, y, block=64, n_batch=2).ordered(0.34)
    b = r.locate(net, y, block=128, n_batch=1).ordered(0.34)
    np.testing.assert_equal(a.xywh, b.xywh)
    assert set(map(tuple, a.xywh[:, :2])) == {
        (2, 2),
        (62, 30),
        (130, 62),
        (62, 66),
        (254, 190),
    }
    np.testing.assert_equal(a.xywh[:, 2:], np.full((5, 2), 16))


def test_correspondence():
    base = np.array([[5, 3, 4, 5], [14, 3, 4, 5], [20, 1, 8, 7], [13, 9, 8, 6]])
    query = np.array([[12, 5], [12, 10], [6, 4], [5, 2], [7, 7]])
    m = correspond.align(query, base)
    assert m.tolist() == [1, 3, -1, 0, -1]
    assert correspond.assess(query, base)["f1"] == pytest.approx(6 / 9)
    assert correspond.align(query, base[:0]).tolist() == [-1] * 5


def test_detector_collision_loss():
    d = torch.zeros(2, 8, 5)
    d[:, 0, :4] = torch.tensor([2.4, 1.7, 12, 19])
    d[:, 1, :4] = d[:, 2, :4] = torch.tensor([2.0, 2.0, 15, 18])
    d[:, 3, :4] = torch.tensor([19.0, 30.0, 13.0, 15.0])
    occupied, first, _, _, _ = fit.targets(d, 8, 8)
    assert (
        occupied.sum() == 4
        and first[0].tolist() == [False, True, False, True] + [False] * 4
    )
    cam = fit.camera("centres")
    pixels = torch.randint(0, 256, (2, 32, 32), dtype=torch.uint8)
    z = cam(fit.jitter(pixels, False))
    loss, m = fit.centre_loss(z, d)
    loss.backward()
    assert m[5] == 4 and all(torch.isfinite(p.grad).all() for p in cam.parameters())
    empty = torch.zeros_like(d)
    assert torch.isfinite(fit.centre_loss(z, empty)[0])


def test_vision_paths():
    torch.manual_seed(2)
    x = torch.randint(255, (4, 48, 48), dtype=torch.uint8)
    boxes = torch.tensor(
        [[1, 1, 19, 18], [44, 43, 22, 14], [35, 27, 16, 20]], dtype=torch.float32
    )
    index = torch.tensor([1, 1, 2])
    array = r.sample(x, boxes, index)
    assert array.shape == (3, 32, 32)
    torch.testing.assert_close(array[:2], r.sample(x[1], boxes[:2]))
    torch.testing.assert_close(
        r.normalize(array), r.normalize(255 - array), atol=2e-6, rtol=1e-5
    )
    eye = r.Fovea(torch.randn(13, 96))
    target = torch.tensor([5, 8, 7])
    loss, _ = fit.class_loss(eye.logits(array), target, 2)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in eye.parameters())
    with torch.inference_mode():
        camera = eye.eval()
        metrics = calibrate.matched_costs(camera, x[1], boxes.numpy(), target.numpy())
        scores, idx = r.inspect(camera, x[1], boxes)
        assert metrics.shape == (3, 7)
        np.testing.assert_equal(metrics[:, -2], idx[:, 0] == target.numpy())
        assert np.all(np.diff(scores, axis=1) <= 0)
