"""Independent visible coverage, schedule and raster checks."""

import itertools
import numpy as np
from PIL import Image
import pytest

from equisymbol.document_eye import glance as g


def cover(band, size, frames, p):
    w, h = size
    x, y, a, z = band.bounds
    score = 0
    for (x0, y0, x1, y1), prob in zip(frames, p, strict=True):
        r = (y1 - y0) / 2
        if (
            x <= max(0, x0 - r)
            and a >= min(x1 + r, w)
            and y <= max(0, y0 - r)
            and z >= min(y1 + r, h)
        ):
            score += round(
                prob * min(1, 64 * (y1 - y0) / (24 * band.pitch)) ** 2 * g.QUANTUM
            )
    return score


def horizontal(size, frames, p, pitches, slots):
    w, h = size
    for u in pitches:
        for cost in range(1, slots + 1):
            for y in range((1 - 2 * cost) * u, h, u):
                best = None
                for x in range(-15 * u, w, u):
                    test = g.Band(x, y, u, cost, 0)
                    test = test._replace(units=cover(test, size, frames, p))
                    if best is None or test.value(size) > best.value(size):
                        best = test
                yield best


def compare(items, slots, size):
    for k in range(1, slots + 1):
        for subset in itertools.combinations(sorted(items, key=lambda b: b.y), k):
            if sum(b.cost for b in subset) > slots:
                continue
            if any(b.bounds[-1] > other.y for b, other in zip(subset, subset[1:])):
                continue
            yield sum(b.value(size) for b in subset)


@pytest.mark.parametrize("seed", range(6))
def test_against_direct_vote_and_exhaustive_subsets(seed):
    rng = np.random.default_rng(seed)
    size = (328 + seed * 40, 190 + seed * 32)
    lo = rng.integers((0, 0), size, (15, 2))
    hi = np.minimum(size, lo + rng.integers(1, 39, lo.shape))
    frames = np.column_stack((lo, hi))
    frames[0] = [0, 0, 20, 19]
    frames[1] = [size[0] - 22, size[1] - 17, *size]
    p = rng.random(len(frames))
    pitches = (32, 48)
    slots = 3
    direct = list(horizontal(size, frames, p, pitches, slots))
    candidates = np.concatenate(
        [c for u in pitches for c in g.weighted(size, frames, p, u, slots)]
    )
    assert direct == list(map(g.Band._make, candidates.tolist()))
    plan = g.choose(size, frames, p, pitches=pitches, slots=slots)
    best = max(compare(direct, slots, size))
    assert sum(b.value(size) for b in plan.bands) == best
    assert plan.area <= size[0] * size[1]
    assert sum(b.cost for b in plan.bands) <= slots
    assert len(plan.record()["bands"]) == len(plan.bands)
    assert plan.render(Image.new("RGB", size)).size == (1024, 896)


def test_large_colour_page_multiple_surfaces():
    size = (900, 7000)
    pic = Image.new("RGB", size, "#EEEEEE")
    boxes = np.array([[1, 1, 34, 49], [712, 6940, 746, 6991]])
    pic.paste("red", tuple(boxes[0]))
    pic.paste("blue", tuple(boxes[1]))
    plan = g.choose(size, boxes, [0.9, 0.7])
    frame = np.asarray(plan.render(pic))
    assert len(plan.bands) >= 2
    assert abs(plan.score - 1.6) < 2 / g.QUANTUM
    assert frame[:, :, 0].max() == frame[:, :, 2].max() == 255
    y0 = np.argwhere(np.all(frame == [255, 0, 0], axis=-1))[:, 0]
    y1 = np.argwhere(np.all(frame == [0, 0, 255], axis=-1))[:, 0]
    assert len(y0) > 0 and len(y1) > 0 and y0.max() < y1.min()
    assert sum(cover(b, size, boxes, [0.9, 0.7]) for b in plan.bands) == round(
        g.QUANTUM * plan.score
    )


def test_fallback_and_invalid_inputs():
    a = np.empty((0, 4), dtype=int)
    im = Image.new("RGB", (32, 80))
    assert g.choose(im.size, a, []).render(im) is im
    assert g.choose(im.size, np.array([[2, 2, 10, 10]]), [1e-20]).bands == ()
    with pytest.raises(ValueError):
        g.choose(im.size, np.array([[2, 2, 33, 10]]), [0.5])
    with pytest.raises(ValueError):
        g.choose(im.size, np.array([[2, 2, 12, 3]]), [np.nan])
    b = g.Band(0, 0, 32, 1, 100)
    with pytest.raises(ValueError):
        g.Plan(im.size, (b, b)).render(im)


def test_dominant_nearby_cluster_can_lose_to_two_regions():
    candidates = [
        g.Band(0, 0, 32, 2, 9),
        g.Band(0, 0, 32, 1, 6),
        g.Band(0, 64, 32, 1, 6),
    ]
    assert g.schedule((112, 128), candidates, 2).bands == tuple(candidates[1:])
