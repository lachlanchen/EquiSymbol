"""Search and optical replay. No held photos."""

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from hashlib import sha256
from equisymbol.visual_dialogue import return_original as m


@pytest.mark.parametrize("n", [1, 31, 32, 33, 64, 65, 527])
def test_decision(n):
    rng = np.random.default_rng(n)
    seen = set()
    for _ in range(8):
        scores = rng.normal(size=n) * 6
        dots = rng.uniform(-1, 1, size=n)
        fast = m.locate(scores, dots.__getitem__)
        full = m.locate(scores, dots.__getitem__, complete=True)
        dense = scores + m.correction(dots)
        assert fast.winner == full.winner == dense.argmax()
        assert fast.score == full.score == dense.max()
        assert np.array_equal(fast.values, full.values[: fast.visited])
        assert fast.padded % 32 == 0 and fast.visited <= n
        assert full.visited == n
        if fast.visited < n:
            assert fast.remaining_upper < fast.score
        seen.add(fast.visited)
    assert seen


def test_tie():
    # First evaluated site is late. Earlier occurrences can win a tie.
    first = np.ones(40)
    dots = np.full(40, 0.5)
    first[:8] = -1.0
    bump = float(m.correction(1.0))
    first[39] = 1.0 + bump
    dots[39] = 0.0
    first[39] = 1.0 - m.correction(dots[39])
    x = m.locate(first, dots.__getitem__)
    assert x.winner == 8 and x.visited == 40
    assert m.locate(first, None).winner == 39
    assert not m.locate(first, None).active


def test_formula():
    dot = np.linspace(-1, 1, 1000)
    q = np.exp(16 * (dot - 0.5))
    expected = np.log((9 * q + 1) / (q + 9))
    correction = m.correction(dot)
    assert np.max(np.abs(correction - expected)) < 5e-15
    assert np.all(np.abs(correction) <= m.CAP)
    with pytest.raises(ValueError):
        m.correction([np.nan])
    with pytest.raises(ValueError):
        m.locate([-np.inf], None)


def test_layout():
    grey = np.zeros((816, 3000), np.uint8)
    b = np.array([[0, 0, 3000, 816], [2999, 815, 3000, 816], [432, 123, 434, 124]])
    reduced = m.region_view(grey, True)
    assert reduced.shape == (174, 640)
    scaled = m.remap(b, grey.shape, reduced.shape)
    assert scaled[0].tolist() == [0, 0, 640, 174]
    assert scaled[1].tolist() == [639, 173, 640, 174]
    for r in scaled:
        assert m.g.word(reduced, r).shape == (32, 128)


def test_optics(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(4)
    net = m.optical.Matcher().eval()
    path = tmp_path / "read.safetensors"
    save_file(net.state_dict(), str(path))
    restored = m.load(sha=sha256(path.read_bytes()).hexdigest(), path=path, parent=True)
    values = np.arange(4096, dtype=np.uint8).reshape(32, 128)
    assert np.array_equal(
        m.vectors(net, values[None]), m.vectors(restored, values[None])
    )
    page = m.Page(restored, values, np.array([[0, 0, 128, 32], [0, 0, 70, 32]]))
    result = page.find([0.0, 0.0], values)
    assert result.winner == 0 and result.move > 2.0
    assert page.find([0.0, 3.0], None).winner == 1
    with pytest.raises(ValueError):
        m.load(sha="wrong", path=path, parent=True)
