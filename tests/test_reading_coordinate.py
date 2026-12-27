"""Independent coverage and shape tests for the prefix reader."""

from itertools import product
from types import SimpleNamespace
import numpy as np
from PIL import Image
import pytest
import torch

from equisymbol import reading_coordinate as d
from equisymbol.ink_span import eye
from research.reading_coordinate import fit


def test_monotone_finite_horizon():
    for row in product((0, 0.25, 0.5, 0.75, 1), repeat=5):
        bins, xy = d.crossings(row)
        expected = []
        for i, val in enumerate(row):
            count = sum(row[:i])
            start = int(np.floor(count + 0.5))
            end = int(np.floor(count + val + 0.5))
            for j in range(start, end):
                expected.append((i, 4 * i + 4 * (j + 0.5 - count) / val))
        assert bins.tolist() == [a for a, b in expected]
        assert np.allclose(xy, [b for a, b in expected], atol=1e-12, rtol=0)
        assert np.all(np.diff(xy) >= 4 - 1e-12)


def test_half_ties_and_plateau():
    assert d.crossings([0.5, 0, 1])[1].tolist() == [4, 12]
    assert d.crossings([np.nextafter(0.5, 0)])[1].size == 0
    assert d.crossings([])[0].size == 0
    for bad in [[0.2, float("nan")], [-0.2], [1.1], [[0, 0.1]]]:
        with pytest.raises(ValueError):
            d.crossings(bad)


def test_coverage_training_cells():
    centers = torch.tensor([[2, 6, 11, 15, 20, 29, 33, 40, 47, 53]])
    page = dict(shift=centers % 4, site=centers // 4, occupied=torch.zeros((1, 16)))
    mass, _, _ = fit.density(page)
    true = torch.zeros_like(mass)
    for x in centers[0]:
        for k in range(int(x - 2), int(x + 2)):
            true[0, k // 4] += 0.25
    assert torch.equal(mass, true)
    got = d.crossings(mass[0].numpy())[1]
    # Piecewise constant interpolation inside cells can move a centre.
    assert np.max(np.abs(got - centers[0].numpy())) <= 1.0


def test_gradients_and_appearance():
    torch.manual_seed(51)
    bank = fit.o.Bank(
        torch.randint(256, (12, 17, 32, 32), dtype=torch.uint8),
        torch.randint(4, 33, (12, 17)),
        torch.arange(4),
        torch.arange(4, 12),
    )
    net = eye.Eye(17)
    net.basis.requires_grad_(False)
    for make in (fit.stretch, fit.o.batch):
        b = make(bank, 4, 24)
        assert b["gray"].shape == (4, 32, 960) and b["valid"].all()
        v = fit.density(b)[0]
        assert (v.sum(1) == 24).all() and (v <= 1).all()
        loss, metrics = fit.cost(net, b)
        loss.backward()
        assert metrics[7].item() == 1 and torch.isfinite(loss)
        assert all(
            torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
            for p in net.parameters()
            if p.requires_grad
        )


def test_query_belongs_to_physical_crossing():
    class View:
        basis = torch.zeros(1)

        def __call__(self, x):
            n = x.shape[0]
            box = torch.full((n, 4, 37), -100.0)
            box[:, :, 0] = torch.tensor([0, -100.0, 100.0, -100.0])
            box[:, :, 8] = 10
            return box, torch.arange(4).view(1, 4, 1).expand(n, 4, 1)

    image = Image.new("L", (16, 1056), 255)
    for i in range(33):
        for x in (3, 11):
            image.putpixel((x, i * 32 + 10), 0)
    boxes, query = d.geometry(SimpleNamespace(eye=View()), image, False)
    assert len(boxes) == 66
    assert query.flatten().tolist() == [0, 2] * 33
    assert all(image.crop(box).getextrema()[0] == 0 for box in boxes)


def test_interval_recount():
    from research.reading_coordinate import grade, recount, study
    from collections import defaultdict
    from itertools import product

    items = defaultdict(list)
    checks = {}
    for i, j, v in product(range(64), range(2), ("sans", "ming", "reference")):
        for mode in ["source"] if v == "reference" else ["source", "erased"]:
            answers = {arm: ((i + j + k) % 3 == 0) for k, arm in enumerate(study.ARMS)}
            row = dict(
                corpus="screen",
                i=i,
                j=j,
                view=v,
                mode=mode,
                face=v,
                source="fixture",
                arms={
                    k: dict(correct=value, status="complete", possible=True)
                    for k, value in answers.items()
                },
            )
            checks[recount.address(row)] = answers
            part = grade.part(row)
            items[part].append(row)
            if part == "browser":
                items[v].append(row)
    err, n = recount.check_arrays(
        recount.recalc(checks), grade.group(items), study.SEED
    )
    assert n == 30 and err < 1e-13


def test_enlargement_is_lossless_at_pixel_level():
    from research.reading_coordinate import grade, release
    from research.ink_span.sheets import Mark
    from research.screen_glass.grade import exact

    im = Image.new("L", (64, 32), 255)
    im.paste(11, (3, 1, 11, 11))
    im.paste(110, (35, 1, 43, 11))
    marks = [Mark("x", (0, 0, 32, 32), 1, 0), Mark("y", (32, 0, 64, 32), 1, 1)]
    _, only = list(grade.masks(im, marks, [(0, 1)], True))[0]
    photo = np.asarray(release.zoom(im).convert("RGB"))
    d = dict(status="complete", passage=[[0, 0, 48, 48], [48, 0, 96, 48]], span=[0, 1])
    assert exact(only, photo, d) == (True, True)
    assert exact(only, photo, d | dict(span=[1, 2])) == (False, True)
