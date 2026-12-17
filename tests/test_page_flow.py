"""Compare the endpoints of one page flow, including unknown writing and repetition."""

from io import BytesIO
import struct
import zlib

import numpy as np
from PIL import Image
import pytest

from equisymbol import page_flow as flow
from equisymbol.alphabet_lines import measure
from equisymbol.uncertain_page import Field
from equisymbol.visual_runs import expected


def part(k, t):
    return struct.pack(">I", len(t)) + k + t + struct.pack(">I", zlib.crc32(k + t))


def test_decode():
    rng = np.random.default_rng(7)
    for w in [1, 2, 3, 8, 9, 15, 16, 17, 18, 24, 33, 91, 512, 1021, 1068]:
        for k in range(5):
            x = rng.integers(0, 256, size=(34, w + 1), dtype=np.uint8)
            x[:, 0] = k
            x[1::3, 1:] = 0
            x[2::3, 4 : w // 2] = 0
            for t in [x, x[:1]]:
                h = len(t)
                z = zlib.compress(t.tobytes())
                d = (
                    b"\x89PNG\r\n\x1a\n"
                    + part(b"IHDR", struct.pack(">IIBI", w, h, 8, 0))
                    + part(b"IDAT", z[:1])
                    + part(b"IDAT", z[1:])
                    + part(b"IEND", b"")
                )
                original, a, method = flow.unpack(d)
                with Image.open(BytesIO(d)) as im:
                    assert method == "gray_png" and im.tobytes() == original.tobytes() == a.tobytes()
                assert not flow.bind()[0].grayscale(d[:-2], len(d) - 2, a.ctypes.data, w, h)
                assert not flow.bind()[0].grayscale(d[:-1] + b"\0", len(d), a.ctypes.data, w, h)


def test_random_resizers():
    rng = np.random.default_rng(7)
    for j in range(300):
        ow = int(rng.integers(1, 1121))
        iw = int(rng.integers(1, 2 * ow + 1))
        ih = int(rng.integers(1, 53))
        a = rng.integers(0, 256, size=(ih + 12, iw + 26), dtype=np.uint8)
        page = flow.Print(a, np.asarray([(7, 4, iw + 7, ih + 4, ow, ow + 24)], "i4"), Image.fromarray(a))
        _, grid, ok = next(flow.grids(page, a))
        assert ok and np.array_equal(grid, next(page.batches())[1]), (iw, ih, ow)


@pytest.mark.parametrize("height", [24, 26, 35, 58])
def test_boxes_and_unseen(height):
    x = np.full((height * 6, 450), 255, dtype=np.uint8)
    for j in range(0, height * 6, height * 2):
        x[j : j + height, 17:73] = 0
        x[j : j + height, 117:225] = 0
        x[j : j + height : 3, 325:434] = 0
    im = Image.fromarray(x)
    ordinary = measure(im)
    page, a = flow.bands(x)
    assert np.array_equal(ordinary.boxes, page.boxes)
    assert np.array_equal(ordinary.ink, page.ink)
    rows = 0
    for (start, grid, fast), (prior, ref) in zip(flow.grids(page, a), ordinary.batches(), strict=True):
        rows += len(grid)
        assert start == prior and np.array_equal(grid, ref)
        assert fast == (height <= 52)
    assert rows == 3
    args = (im, ordinary.boxes[:, :4], np.full(3, -1), np.zeros(3), ())
    field = flow.GrayField(*args, x)
    previous = Field(*args)
    for i, j in [(0, 3), (1, 3), (0, 1)]:
        assert previous.stream(i, j) == field.stream(i, j) == field.stream(i, j, proposed=True)
    with pytest.raises(ValueError):
        field.stream(0, 4)
    with pytest.raises(ValueError):
        flow.bands(x[:, ::2])


def test_other_image_modes():
    for kind, fmt, want in [("L", "JPEG", "standard_gray"), ("RGBA", "PNG", "standard_color")]:
        f = BytesIO()
        Image.new(kind, (18, 18)).save(f, format=fmt)
        a, _, method = flow.unpack(f.getvalue())
        assert a.size == (18, 18) and method == want


def test_sparse_overlap():
    rng = np.random.default_rng(2103)
    largest = 0
    for m, n in [(1, 959), (15, 2), (21, 431), (37, 802), (48, 64), (470, 490)]:
        for k in (1, 2, 4, 23):
            q = rng.integers(0, k, size=m)
            for exp in (1, 4, 72):
                p = rng.random((k + 1, n)) ** exp
                p = (p / p.sum(axis=0)).astype("f4")
                p[:, -3:] = 0
                p[0, -3:] = 1
                probability = p[q]
                ref = expected(q, probability)
                actual = flow.run_probabilities(q, probability)
                assert np.array_equal(ref[m:], actual[m:])
                largest = max(largest, np.abs(ref - actual).max())
                assert np.allclose(ref, actual, rtol=1.3e-7, atol=2**-26)
    assert 0 < largest < 1e-6


def test_omission_not_roundoff():
    p = np.full((1, 959), 2**-37, dtype="f4")
    ref = expected([0], p)
    approx = flow.run_probabilities([0], p)
    assert 0 < ref[0, 8] < 2**-26 and approx[0, 8] == 0
    assert np.array_equal(ref[1:], approx[1:])
    for x in [0.125, 0.999, 1.0]:
        p[:, ::16] = x
        p[:, 1::16] = 0
        q = np.zeros(34, dtype="i4")
        p34 = np.repeat(p[:, :920], 34, axis=0)
        ref = expected(q, p34)
        actual = flow.run_probabilities(q, p34)
        assert np.allclose(actual, ref, rtol=1.3e-7, atol=2**-26)


def test_checks():
    for q, a in [
        ([-2], [[0]]),
        ([-1], [[0.7]]),
        ([1, 1], [[1], [0.2]]),
        ([1, 2], [[0.8], [0.8]]),
        ([0], [[np.nan]]),
        ([0], [[1.1]]),
        ([0], np.zeros((1, 960))),
        ([0], np.zeros((2, 2))),
    ]:
        with pytest.raises(ValueError):
            flow.run_probabilities(q, a)
