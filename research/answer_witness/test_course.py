from collections import Counter

import numpy as np
import torch

from equisymbol.phrase_reader import Reader, Field
from equisymbol.answer_witness import Witness, criterion
from .course import Cycle, match, generate


def test_competing_draws():
    # Drawing repeatedly from a small group still visits all distinct members first.
    draw = Cycle([1, 2, 3, 4], np.random.default_rng(42))
    seq = draw.draw(7) + draw.draw(9)
    assert all(sorted(seq[k : k + 4]) == [1, 2, 3, 4] for k in range(0, 16, 4))


def test_maximal_matching_preserves_both_marginals():
    pages = "ABCDDCAB"
    rows = match([0, 0, 1, 2, 2, 3], [4, 4, 4, 5, 6, 7], pages, [7] * 8)
    assert Counter(i for i, j, y in rows) == Counter([0, 0, 1, 2, 2, 3])
    assert Counter(j for i, j, y in rows) == Counter([4, 4, 4, 5, 6, 7])
    assert sum(y for _, _, y in rows) == 4
    assert all(y == (pages[i] == pages[j]) for i, j, y in rows)


def test_exclusion():
    eligible = np.ones(40, dtype=bool)
    eligible[5:9] = False
    lang = np.repeat([0, 1], 20)
    absence = np.tile([False, True], 20)
    pages = np.arange(40) // 2
    x, d = generate(eligible, lang, absence, pages, np.arange(40), requests=(48, 16), epochs=3)
    y, e = generate(eligible, lang, absence, pages, np.arange(40), requests=(48, 16), epochs=3)
    assert np.array_equal(x, y) and d == e
    assert d["distinct"] == 36 and d["appearances"] == 384 and (x[:, :, :, 2].sum() > 0)


def test_logits_and_offset():
    z = torch.tensor([-0.6, -1.3, 0.2, 0.1], dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([True, False])

    def gap(x):
        return criterion(x, mask, True) - criterion(x, mask, False)

    assert torch.allclose(gap(z), gap(z + torch.tensor([8.0, 8.0, -4.0, 9.0])))
    assert criterion(z, mask & False, True) == criterion(z, mask, False)
    g = torch.autograd.grad(gap(z), z)[0]
    assert g[0] < 0 and abs(g[1] + g[0]) <= 1e-15 and not (g[2:] != 0).any()


def test_second_read_only_updates_verifier():
    torch.manual_seed(928)
    reader = Reader(1000).eval().requires_grad_(False)
    witness = Witness()
    marks = torch.tensor([[1, 2, 2, 4, 4, 4, 5, 6, 0], [1, 1, 2, 4, 4, 4, 5, 6, 6]])
    words = torch.tensor([[0, 8, 9, 2, 10, 20, 30, 2, 1], [0, 7, 8, 2, 10, 20, 30, 2, 1]])
    field = Field(
        words, marks, torch.randn(2, 9, 384), torch.rand(2, 9, 18), torch.tensor([[3, 5], [3, 6]])
    )
    start = torch.tensor([4 * 96 + 2, 7 * 96 + 1])
    _, w = witness.pool(field, reader, start)
    assert torch.allclose(w.sum(2), torch.ones(2, 2))
    assert torch.allclose(w[:, 1, 4], torch.tensor([2 / 3, 0.0]))
    assert torch.allclose(w[:, 0, 1], torch.tensor([1 / 3, 2 / 3]))
    y = witness(reader, field, start, torch.tensor([0.2, 0.52]))
    criterion(y, torch.tensor([True]), True).backward()
    assert all(p.grad is None for p in reader.parameters())
    assert witness.marker.grad.norm() > 0 and witness.layers[0].qkv.up.weight.grad.norm() > 0
    assert sum(p.numel() for p in witness.parameters()) + 20519132 < 21275320
