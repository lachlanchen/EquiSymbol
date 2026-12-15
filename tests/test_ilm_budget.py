"""Cross-check real packed weights and every field of the fixed-point feature map."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from radial import stream_landmarks as reference
from radial.stream_glance_reader import Reader
from radial.ilm import budget as cpu
from radial.ilm.weights import read_file
from radial.stream_folio import Glyph, Folio


def feature_oracle(x, q):
    page = torch.as_tensor(np.asarray(x, dtype=np.int64) + 1).view(1, -1)
    return reference.features(page, torch.tensor([[q, page.size(1) - q]]), "budget")[0].numpy()


def check(x, q):
    expected = feature_oracle(x, q)
    actual = cpu.features(x, q)
    np.testing.assert_array_equal(expected, actual)
    np.testing.assert_array_equal(actual, cpu.features((len(x) - 1) - np.asarray(x), q))


def test_boundaries_and_extremes():
    for size in [2, 3, 5, 7, 8, 9, 15, 16, 17, 99, 257, 959, 960]:
        for q in {1, size - 1, size // 2}:
            check(np.zeros(size, dtype=np.int64), q)
            check(np.arange(size), q)
            check(np.arange(size) % min(3, size), q)
            check([0] * q + [1] * (size - q), q)


def test_repeats():
    rng = np.random.default_rng(619)
    for i in range(200):
        n = int(rng.integers(2, 961))
        q = int(rng.integers(1, n))
        x = rng.integers(0, int(rng.integers(1, 1 + min(n, 35))), n)
        check(x, q)


@pytest.mark.parametrize(
    "x,q",
    [
        ([], 1),
        ([2, 3], 1),
        ([0, 1], False),
        ([-1, 0], 1),
        ([1.0, 2.0], 1),
        ([1] * 961, 19),
        ([0, 0], 0),
        ([1] * 3, 3),
        ([[1, 2, 3]], 1),
    ],
)
def test_contract(x, q):
    with pytest.raises(ValueError):
        cpu.features(x, q)


def test_model_equivalence():
    rng = np.random.default_rng(367)
    bank = [
        Glyph.from_image(Image.fromarray(rng.integers(256, size=(10 + i, 9 + i, 4), dtype=np.uint8)))
        for i in range(8)
    ]
    kernel = cpu.budget()
    net = reference.Landmarks("budget")
    net.load_state_dict(
        {k: torch.from_numpy(v) for k, v in read_file(cpu.FILE, cpu.PIN).items()}, strict=True
    )
    ref = Reader(net.eval().requires_grad_(False), fit=cpu.PIN)
    for n, q in [(3, 1), (49, 14), (659, 68), (960, 123)]:
        xs = [bank[i] for i in rng.integers(8, size=n)]
        a, b = Folio(tuple(xs[:q])), Folio(tuple(xs[q:]))
        seen = ref.observe([(a, b)])
        with torch.inference_mode():
            raw = ref.layer(seen.page, seen.bank).reshape(-1, 96)[q:n].detach().numpy()
        got = kernel.reader.eye.logits(kernel.reader.eye.observe(a, b))
        np.testing.assert_allclose(got, raw, atol=1e-4, rtol=0)
        assert got.argmax() == raw.argmax()
        answer = kernel.read(a, b)
        assert answer.visual == Folio.read(answer.png()) and answer.stop == "edge"
        assert answer.origin[0]["position"] == int(got.argmax() // 96)


def test_wrong_state():
    from radial.stream_glance_cpu import native

    state = read_file(cpu.FILE, cpu.PIN)
    with pytest.raises(ValueError, match="packing"):
        cpu.BudgetEye(state, lib=native())
    state.pop("extension.entry.weight")
    with pytest.raises(ValueError, match="projection"):
        cpu.BudgetEye(state)
