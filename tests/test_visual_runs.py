from __future__ import annotations
from itertools import product
import numpy as np
from PIL import Image
import pytest
from equisymbol.visual_runs import detect, expected
from radial.ilm import line_boxes as original, line_geometry
from radial.stream_attention_transfer import positions


def brute(q, params):
    n, c = params.shape
    out = np.zeros((len(q) + n, 18))
    for page in product(range(c), repeat=n):
        p = params[np.arange(n), page].prod()
        if p:
            val = np.array(q + list(page), dtype=int) + 2
            out += p * (positions(val, len(q)).astype(float) / 255)
    return out


def test_duplicate_overlap():
    # P(AA occurs) in three fair independent draws is 3/8. The two
    # placements overlap. Pretending independence would give 7/16.
    a = expected([7, 7, 7], np.full((3, 3), 0.5))
    assert list(a[:, 10]) == [0.375, 0.375, 0, 0.25, 0.25, 0]
    assert a[0, 8] == 0.875
    assert a[3, 8] == 0.5
    assert not np.any(expected([-1], [[0.0, 0.0]])[:, 8:])


def test_law_exhaustive():
    rng = np.random.default_rng(16)
    for q in (
        [0, 0, 1, 1, 2],
        [0, 1, 0, 1, 0, 1],
        [0, 0, 0, 0],
        [1, 0, 0, 1, 0],
        [2, 1, 1, 0, 2, 1, 1, 0],
    ):
        for n in (2, 4, 6):
            par = rng.dirichlet([0.8, 0.9, 2.0], size=n)
            a = expected(q, par[:, q].T)
            np.testing.assert_allclose(a, brute(q, par), rtol=0, atol=2e-7)
    for q in ([0, 1, 0, 1, 0, 1, 0, 1], [0] * 8):
        v = rng.dirichlet([0.5, 0.7], size=10)
        np.testing.assert_allclose(expected(q, v[:, q].T), brute(q, v), rtol=0, atol=2e-7)


def test_exact_certainty():
    rng = np.random.default_rng(295)
    for m, n in ((1, 1), (1, 959), (71, 880), (192, 768), (443, 517), (959, 1)):
        for c in (1, 2, 93):
            q = rng.integers(c, size=m)
            p = rng.integers(c, size=n)
            if min(m, n) > 16:
                p[:17] = q[-17:]
            np.testing.assert_array_equal(
                expected(q, q[:, None] == p[None]), positions(np.r_[q, p] + 1, m).astype("f4") / 255
            )


def test_long_self_border():
    # For lengths k=1,2,4,8,16 an independent run-length Markov chain
    # gives P(at least one match) without a first-occurrence recurrence.
    probability = np.linspace(0.15, 0.999, 229)
    a = expected([6] * 24, np.broadcast_to(probability, (24, 229)))
    for i, k in enumerate((1, 2, 4, 8, 16)):
        v = np.zeros(k)
        v[0] = 1
        for p in probability:
            v = np.r_[v.sum() * (1 - p), v[:-1] * p]
        np.testing.assert_allclose(a[0, 8 + i * 2], 1 - v.sum(), atol=2e-7)


@pytest.mark.parametrize(
    "q,m",
    [
        ([1, 2], [[0.9], [0.4]]),
        ([1], [[float("nan")]]),
        ([1, 1], [[0.3], [0.5]]),
        ([-1], [[0.1]]),
        ([-2], [[0.0]]),
        ([1], [[0.0] * 960]),
        ([1], []),
        ([], [[]]),
        ([5.8], [[0.5]]),
        ([2**32], [[0.1]]),
    ],
)
def test_invalid_law(q, m):
    with pytest.raises(ValueError):
        expected(q, m)


def test_centers_agree():
    gen = np.random.default_rng(298)
    for h, w in ((32, 400), (34, 921), (91, 1173)):
        ink = gen.integers(0, 256, (h * 5, w), dtype=np.uint8)
        pic = Image.fromarray(ink)
        bands = [line_geometry.normalize_line(pic, i * h, (i + 1) * h) for i in range(5)]
        n = max(b.picture.width for b in bands) // 2
        for _ in range(8):
            a = gen.normal(-0.05, 1.5, (len(bands), n, 4)).astype("f4")
            a[0, :, 0] = -10
            a[2, 5:8, 0] = 17
            rows = []
            for line, (b, scores) in enumerate(zip(bands, a, strict=True)):
                points = original.centers(scores[: b.picture.width // 2])
                rect = original.boxes(b, points, ink)
                rows.extend(
                    (line, p.index, int(p.space > 0.5), *box)
                    for p, box in zip(points, rect, strict=True)
                )
            actual = detect(bands, a, ink)
            assert len(actual)
            np.testing.assert_array_equal(actual, rows)
        a[0, 0, 3] = np.nan
        with pytest.raises(ValueError):
            detect(bands, a, ink)
        with pytest.raises(ValueError):
            detect(bands, np.nan_to_num(a), ink, limit=1)
