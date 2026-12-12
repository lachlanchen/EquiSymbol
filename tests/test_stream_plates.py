"""Small synthetic fixtures for the plate learner and geometric audit."""

import cv2
import numpy as np
from PIL import Image
import pytest
import torch

from radial.stream_folio import Folio
from radial.stream_plate import Specimens, Item, overlap, unpack, select, capture, plane, PageReader
from research.train_stream_plates import batch, dense_targets, losses, match, page, lr, STEPS


def test_plane_uses_alpha_and_whole_page():
    raw = Image.new("RGBA", (123, 246), (15, 7, 24, 0))
    x, scale = plane(raw)
    assert x.shape == (864, 432) and x.max() == 0
    assert abs(scale[0] - 864 / 246) < 1e-7


def test_training_displacement_recovers_centres_and_roles():
    target = dense_targets([[62.0, 70.0, 28.0, 40.0, 1], [134.0, 14.0, 8.0, 8.0, 2]])
    predicted = np.zeros((9, 40, 40), dtype="f4")
    predicted[0] = np.where(target[0] > 0.90, 5.0, -20.0)
    predicted[1:5] = target[1:5]
    for i in range(4):
        predicted[5 + i] = target[5] == i
    r = unpack(predicted, (1.0, 1.0), (160, 160))
    detections = select(r, (160, 160), 0.6, 0)
    assert [v.role for v in detections] == ["head", "strip"]
    assert overlap(detections[1].box, (48, 50, 76, 90)) > 0.87
    assert not select(r, (80, 80), 0.999, 0)
    assert len(unpack(predicted, (1.0, 1.0), (80, 80))) == 1
    predicted[3, 20, 20] = np.nan
    with pytest.raises(ValueError):
        unpack(predicted, (1.0, 1.0), (160, 160))


def test_collision_and_near_border():
    pic = Image.fromarray(np.random.default_rng(68).integers(256, size=(64, 32, 4), dtype="u1"))
    raw = np.zeros((9, 16, 8), np.float32)
    raw[0] = -10
    raw[0, 0, 0] = 8
    raw[0, 4, 0] = 6
    raw[2, 4, 0] = -1.75
    items = select(unpack(raw, (1.0, 1.0), pic.size), pic.size, 0.5, 0.08)
    assert len(items) == 1
    f = capture(pic, items)
    assert f.cells[0].text is f.cells[0].suggested is None
    assert f.cells[0].rgba == pic.crop(f.cells[0].box).tobytes()
    back = Folio.read(f.framed())
    assert back.fingerprint == f.fingerprint
    with pytest.raises(ValueError):
        capture(pic, [Item(1, "head", (0, 0, 33, 1))])


def test_maximal_count_then_iou_and_dark_ink():
    a = [[0, 0, 10, 10], [4, 0, 14, 10]]
    b = [[1, 0, 11, 10], [0, 0, 7, 10]]
    assert [(i, j) for i, j, _ in match(a, b)] == [(0, 1), (1, 0)]
    assert not match([], a) and not match(a, [])
    truth = [dict(kind="strip", box=[0, 0, 10, 10])]
    val = page(cv2.integral(np.ones((14, 14), "u1")), truth, [[2, 0, 12, 10]], ["strip"])
    assert val["ink"] == 100 and val["recovered"] == 80 and val["complete"] == val["role"] == 1


def test_mini_batch_loss_and_empty_fields():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    generator = np.random.default_rng(1)
    model = Specimens()
    entries = [
        (np.zeros((240, 320), "f4"), np.array([[20, 40, 64, 90, 2]], "f4")),
        (np.ones((240, 320), "f4"), np.empty((0, 5), "f4")),
    ]
    x, t = batch(entries, generator)
    assert t[:, 0].sum() > 0
    components = losses(model(x), t)
    assert components.isfinite().all() and min(components) > 0
    components.sum().backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())
    z = losses(model(x), torch.zeros_like(t))
    assert z[0] > 0 and (z[1:] == 0).all()
    assert lr(1) < lr(159) < lr(160) and lr(STEPS) == 0.00008
    with pytest.raises(ValueError):
        PageReader(model, 0.0, 0.0)
