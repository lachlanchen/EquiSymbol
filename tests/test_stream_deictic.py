"""Reference and order tests that do not open any released data."""

from dataclasses import replace
from hashlib import sha256
from random import Random
import math

import pytest
import numpy as np
from PIL import Image
import torch
from safetensors.torch import save

from radial.stream_deictic import Reader, Pointer, rotate, relation, picture
from radial.stream_spot import objective
from radial.stream_folio import Glyph, Folio
from research.stream_referent_pairs import opposite, four, schedule
from research.train_stream_deictic import order_for_arm, rate


def form(i):
    im = Image.new("RGBA", (11, 14), (i, 30 + i, 0, 180))
    im.putpixel((0, 1), (2, 190, 24, 121))
    return Glyph.from_image(im)


def test_lexical_shadows_have_no_effect():
    a = form(1)
    b = replace(a, text="水", suggested="火", confidence=0.8, box=(1, 1, 12, 15))
    assert np.array_equal(picture(a), picture(b))
    assert a.digest != form(2).digest and not np.array_equal(picture(a), picture(form(2)))
    assert float(np.square(picture(a)[256:]).sum()) == 4


def test_mask_norm_and_gradient():
    torch.manual_seed(841204)
    net = Reader()
    matrix = torch.randn(3, 20, 512)
    ask = torch.tensor([3, 6, 6])
    lengths = torch.tensor([6, 6, 8])
    scores = net(matrix, ask, lengths)
    assert torch.isfinite(scores).sum((1, 2)).tolist() == [12, 21, 24]
    assert int(torch.isfinite(scores[0]).diagonal().sum()) == 6
    other = matrix.clone()
    for i, n in enumerate(lengths):
        other[i, n:] += 999
    torch.testing.assert_close(net(other, ask, lengths), scores)
    for i, n in enumerate(lengths):
        t = net(matrix[i : i + 1, :n], ask[i : i + 1], lengths[i : i + 1])
        torch.testing.assert_close(t[0], scores[i, :n, :n], rtol=5e-5, atol=5e-6)
    answers = torch.tensor([[[0, 1], [3, 4]], [[4, 4], [-1, -1]], [[6, 7], [0, 2]]])
    nll, _ = objective(scores, answers)
    p = scores[0].flatten().softmax(0).reshape(20, 20)
    torch.testing.assert_close(nll[0], -(p[0, 1] + p[3, 4]).log())
    nll.mean().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in net.parameters())
    assert sum(p.numel() for p in net.parameters()) < 500000


def test_maximal_width():
    net = Reader()
    v = torch.zeros(1, 256, 512)
    n = torch.tensor([256])
    m = torch.isfinite(net(v, n, n)[0])
    assert m[0, 95] and not m[0, 96] and m[-1, -1] and not m[75, 74]


def test_relative_scores():
    torch.manual_seed(3)
    a, b = torch.randn(2, 1, 5, 24)
    net = Reader()

    def dot(offset):
        return (
            torch.stack(
                [rotate(x, net.cos[offset : offset + 5], net.sin[offset : offset + 5]) for x in (a, b)]
            )
            .prod(0)
            .sum(-1)
        )

    torch.testing.assert_close(dot(0), dot(7))
    q, k = torch.randn(2, 1, 1, 24)

    def one(s, t):
        return (rotate(q, net.cos[s], net.sin[s]) * rotate(k, net.cos[t], net.sin[t])).sum()

    torch.testing.assert_close(one(0, 7), one(90, 97), rtol=1e-4, atol=1e-4)


def test_interaction_cancels_offsets():
    x = torch.zeros(2, 3, 3, dtype=torch.float64, requires_grad=True)
    p = torch.tensor([[0, 0], [2, 2]])
    b = torch.tensor(
        [
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]],
            [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 5.0]],
        ]
    )
    y = relation(x + b, p, p.flip(0))
    torch.testing.assert_close(y, torch.full_like(y, math.log1p(math.exp(-4))))
    offsets = torch.tensor([5.0, -13.0])[:, None, None] + torch.arange(9).reshape(1, 3, 3)
    torch.testing.assert_close(relation(x + b + offsets, p, p.flip(0)), y)
    y.mean().backward()
    assert x.grad[0, 0, 0] == -x.grad[1, 0, 0] < 0
    assert x.grad[1, 2, 2] == -x.grad[0, 2, 2] < 0


def test_visible_swaps():
    a, b = ("pic", "a"), ("pic", "b")
    v = four("", ",", [" left", " right"], [a], [b])
    assert len(v) == 4
    assert [row[j : k + 1] for row, (j, k), _ in v] == [[a], [b], [b], [a]]
    assert [row[j : k + 1] for row, _, (j, k) in v] == [[b], [a], [a], [b]]
    assert v[0][0][:3] == v[1][0][:3] and v[0][0][3:] == v[2][0][3:]


def test_schedule():
    rng = Random(8)
    choices = torch.tensor([opposite(rng) for _ in range(2000)])
    c = choices.flatten()
    idx = order_for_arm(5 + torch.arange(8000), 5, c)
    assert torch.equal((idx - 5) // 2, torch.arange(8000) // 2)
    assert (idx[::2] == idx[1::2]).sum() in range(1750, 2250)
    lens = np.array([[rng.randrange(1, 257) for _ in range(4)] for k in range(2000)])
    shape, order = schedule(np.array([13, 29, 37, 5, 7]), lens, 172)
    assert np.all(np.sort(order) == np.arange(8005)) and np.all(shape[:, 0] * shape[:, 2] <= 16384)
    for n, start, ct, block in shape:
        part = order[start : start + ct]
        if block:
            grouped = (part - 5).reshape(-1, 4)
            assert np.all(grouped % 4 == np.arange(4))
            assert np.all(lens[grouped[:, 0] // 4] <= n)
    assert rate(40, 1000) == pytest.approx(0.001)
    assert rate(1000, 1000) == pytest.approx(5.0e-5)


def test_pointer_preserves_rgba_and_rejects_wrong_weights(tmp_path):
    p = tmp_path / "w"
    p.write_bytes(save(Reader().state_dict()))
    with pytest.raises(ValueError):
        Pointer.load(p, "b" * 64)
    reader = Pointer.load(p, sha256(p.read_bytes()).hexdigest())
    q = Folio((form(4),))
    out = reader.select(q)
    assert (
        out.field == "question"
        and out.chosen.cells[0].rgba == q.cells[0].rgba
        and out.next_probability == 0.0
    )
    with pytest.raises(ValueError):
        reader.select(Folio(()))
    with pytest.raises(ValueError):
        reader.select(Folio(q.cells * 256), q)


def test_pointer_crossing_respects_raw_subject():
    class UseSecond(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.x = torch.nn.Parameter(torch.zeros(()))

        def forward(self, shape, q, n):
            scores = shape.new_full((1, 5, 5), -torch.inf)
            scores[0, 3, 4] = 0.0
            return scores

    q = Folio((form(1), form(2)))
    s = Folio((form(3), form(4), form(5)))
    got = Pointer(UseSecond()).select(q, s)
    assert got.field == "subject" and (got.begin, got.end) == (1, 3)
    assert got.chosen.cells == s.cells[1:]
