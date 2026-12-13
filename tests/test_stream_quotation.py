import math
import numpy as np
import pytest
import torch
from radial.stream_folio import Folio, Glyph
from radial.stream_quotation import overlap, layout, link, losses, maximum, LineReader, Reader


def test_overlap():
    a = np.array([9, 4, 1, 9, 4, 1, 2])
    b = np.array([9, 4, 1, 2])
    assert overlap(a, b).tolist() == [[3, 1], [2, 2], [1, 3], [4, 1], [3, 2], [2, 3], [1, 4]]
    r = overlap(np.ones(45), np.ones(50))
    assert max(r[:, 0]) == 32 and r[-1].tolist() == [1, 32]
    assert overlap(np.array([6, 3]), b).sum() == 0


def test_arbitrary_colour_and_forged_metadata():
    def g(k, text):
        return Glyph(1, 1, bytes([k, 0, 1, 0]), text=text)

    space = g(0, "\n")
    page = Folio((g(1, "a"), g(2, "b"), space, g(2, None)))
    q = Folio((g(2, "a"),))
    x, y, d, m = link(q, page, space, "match")
    assert np.array_equal(x[0], y[0])
    assert m.tolist() == [[0, 0], [1, 1], [0, 0], [1, 1]]
    assert d.tolist() == [[1, 2], [2, 1], [0, 0], [1, 1]]
    model = Reader(LineReader(), space, "match")
    reply = model.quote(q, page)
    assert reply.chosen.cells == page.cells[reply.begin : reply.end] and space not in reply.chosen.cells
    with pytest.raises(ValueError):
        model.quote(q, Folio((space,)))


def test_exact_normalization_and_legal_pairs():
    rng = np.random.default_rng(12345)
    for _ in range(20):
        d = layout(np.asarray([0, 1, 2, 3, 0, 0, 1, 2, 0, 8]), 0)
        z = rng.normal(size=(len(d), 2))
        z[d[:, 0] == 0] = -np.inf
        pairs = np.array([(i, i + u) for i, v in enumerate(d[:, 1]) for u in range(v)])
        h = torch.tensor(z, requires_grad=True)
        p = len(pairs)
        err = losses(h.expand(p, -1, -1), torch.tensor(d).expand(p, -1, -1), torch.tensor(pairs))
        assert math.isclose(float(torch.exp(-err).sum()), 1.0, abs_tol=1e-10)
        a, b, lp = maximum(z, d)
        assert tuple(pairs[err.argmin()]) == (a, b - 1)
        assert abs(float(err.min()) + lp) < 1.0e-10
        err.mean().backward()
        assert torch.isfinite(h.grad).all()


def test_joint_mode_can_skip_largest_start():
    d = layout(np.arange(5), -1)
    z = np.zeros((5, 2))
    z[0, 0] = 0.2
    a, b, p = maximum(z, d)
    assert (a, b) == (4, 5)
