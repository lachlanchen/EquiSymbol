"""Dense and streamed evidence must describe the same visual distribution."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageOps
import torch

from equisymbol.alphabet_attention import sequential, QuestionInput
from equisymbol.alphabet_lines import measure
from equisymbol.uncertain_page import prepare
from equisymbol.visual_features import pack
from equisymbol.visual_runs import detect
from equisymbol.vision import VisualInput
from radial.ilm.tokens import Pieces


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(171941)


def plane(rng):
    a = np.full((244, 373), 231, np.uint8)
    for y in range(12, 222, 30):
        a[y : y + 13, 4:-6] = rng.integers(19, 221, (13, 363), dtype=np.uint8)
        a[y - 3 : y - 2, 14:22] = 113
    return Image.fromarray(a)


def compare(page, rng):
    ink, lines = prepare(page)
    fast = measure(page)
    assert np.array_equal(ink, fast.ink)
    assert fast.boxes.tolist() == [
        [*b.box, round(b.scale * (b.box[2] - b.box[0])), b.picture.width] for b in lines
    ]
    for (i, one), (j, two) in zip(pack(lines), fast.batches(), strict=True):
        assert i == j and np.array_equal(one, two)
        raw = rng.normal(size=(len(one), one.shape[-1] // 2, 4)).astype(np.float32)
        raw[:, :, 0] = -2
        raw[:, 15::18, 0] = 5
        raw[:, :, 1] = 0
        assert np.array_equal(detect(lines[i : i + len(one)], raw, ink), fast.cuts(j, raw))


def test_layout(rng):
    p = plane(rng)
    compare(p, rng)
    compare(ImageOps.invert(p), rng)
    for _ in range(12):
        a = rng.integers(0, 256, (145, 194), dtype=np.uint8)
        a[:, [0, -1]] = a[[0, -1], :].mean().astype(np.uint8)
        compare(Image.fromarray(a), rng)
    # More than one camera batch, including high and low contrast.
    a = np.zeros((512, 100), np.uint8)
    a[::8, :] = 133
    a[1::8, :] = 201
    compare(Image.fromarray(a), rng)


def test_layout_guard(rng):
    for bad in (Image.new("RGBA", (32, 32)), Image.new("L", (30, 30), 173)):
        with pytest.raises(ValueError):
            measure(bad)
    p = measure(plane(rng))
    with pytest.raises(ValueError):
        p.cuts(0, np.zeros((1, 1, 2)))
    with pytest.raises(ValueError):
        p._replace(boxes=p.boxes.astype("f8")).cuts(0, np.zeros((1, 16, 4)))


def test_unified_question():
    layer = VisualInput()
    model = SimpleNamespace(layer=layer, prepare=layer.prepare)
    q = QuestionInput(model)
    phrase = "What is 图形? \U00020000Ω"
    expected = model.prepare(phrase)
    fast = q.prepare(phrase)
    assert fast.working.fingerprint == expected.working.fingerprint
    assert fast.visual == expected.working.visual
    assert all(g.text is None and g.suggested is None for g in fast.visual.cells)
    tokens = Pieces.external([phrase.encode()[:10], phrase.encode()[10:]])
    assert q.prepare(tokens).working.fingerprint == expected.working.fingerprint
    assert q.prepare(fast.visual).working.fingerprint == expected.working.fingerprint
    assert q.prepare(fast) is fast
    with pytest.raises(ValueError):
        q.prepare("")


def fixture(m, n, q, device):
    g = torch.Generator().manual_seed(9227092)

    def rows(n, k):
        mat = torch.randn(n, k, generator=g)
        return (mat / mat.norm(dim=1, keepdim=True)).to(device).half()

    key = rows(n, 256)
    x = rows(m, 256)
    v = rows(n, 128)
    # A maximum split over tiles including the last tail.
    x[-1] = key[n - 1] = key[0]
    if m >= 3:
        x[0] = key[2]
    slots = 2 * torch.arange(n, device=device)
    gaps = torch.arange(m, device=device) == 1
    ids = torch.arange(q, device=device).remainder(min(n, 5))
    keep = ids != 1
    return x, key, v, torch.tensor(32.0, device=device), slots, gaps, ids, keep, 0.5


def check(f, data, tol, rtol):
    x, k, v, s, slots, gaps, q, keep, th = data
    out, winner, y = f(*data)
    p = (x @ k.T).float().mul(s).softmax(-1)
    p[gaps] = 0
    p[gaps, 0] = 1
    m, j = p.max(-1)
    assert torch.equal(j, winner) and int(winner[-1]) == 0
    assert torch.equal(out[0].long(), j)
    assert torch.equal(out[1].long(), torch.where(gaps | ((j > 0) & (m >= th)), slots[j], -1))
    torch.testing.assert_close(out[2], m, atol=rtol, rtol=rtol)
    torch.testing.assert_close(out[3:].T, p[:, q] * keep, atol=rtol, rtol=rtol)
    torch.testing.assert_close(y, p @ v.float(), atol=tol, rtol=tol)
    for i in range(len(q)):
        assert torch.equal(out[3 + i], out[3 + int(q[i])])


@pytest.mark.parametrize("block", [1, 3, 17, 128, 224])
def test_bounded(block):
    data = fixture(17, 207, 11, "cpu")
    check(lambda *a: sequential(*a, block=block), data, 1e-6, 1e-6)


def test_exhaustive_ties_and_order():
    import itertools

    for digits in itertools.product((0, 1, 2), repeat=5):
        a = torch.tensor(digits, dtype=torch.float32)[:, None]
        v = torch.eye(len(a))
        q = torch.tensor([0, 4, 0])
        y, i, b = sequential(
            torch.ones(1, 1),
            a,
            v,
            torch.tensor(1.0),
            torch.arange(5),
            torch.tensor([False]),
            q,
            torch.tensor([True, True, False]),
            0.5,
            block=2,
        )
        p = a[:, 0].softmax(0)
        torch.testing.assert_close(b[0], p)
        assert int(i[0]) == digits.index(max(digits))
        assert y[-1, 0] == 0


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1" and not torch.cuda.is_available(),
    reason="Use TRITON_INTERPRET=1 for a CPU replay of the accelerator kernels",
)
def test_real_kernels():
    from equisymbol.alphabet_tiles import contract, scratch

    dev = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
    for m, n, q in [(2, 1, 1), (1, 35, 3), (5, 146, 9), (33, 673, 36), (14, 2061, 12)]:
        check(contract, fixture(m, n, q, dev), 3e-4, 4e-6)
    values = fixture(33, 146, 69, dev)
    out, choices, _ = contract(*values)
    exact = (values[6][:, None] == choices[None, :]) & values[7][:, None]
    assert exact.any()
    assert torch.equal(out[3:][exact], out[2][None, :].expand_as(exact)[exact])
    assert scratch(960, 28534) == scratch(960, 2**24) < 16 * (1 << 20)
    data = list(fixture(8, 33, 4, dev))
    data[2] = data[2][:, 2:]
    with pytest.raises(ValueError):
        contract(*data)
