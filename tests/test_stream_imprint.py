from itertools import product

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch

from radial.stream_plate import Item
from radial.stream_imprint import vertical
from radial.stream_column import single_logmass
from radial.stream_letter import letter_bounds, conditional, intervals


def test_vertical_rulings():
    sheet = Image.new("L", (1000, 800), 255)
    d = ImageDraw.Draw(sheet)
    items = []
    for j in range(5):
        y = 70 + j * 130
        d.rectangle((735, y, 785, y + 130), outline=0, width=2)
        for i in range(3):
            t = y + 26 + 29 * i
            d.rectangle((749, t, 771, t + 22), outline=0, width=2)
        items.append(Item(1.0, "column", (603, y + 25, 690, y + 105)))
    out = vertical(sheet, items, range(5))
    assert len(out) == 5
    for label in out:
        assert len(label.letters) == 3
        for cell in label.letters.cells + (label.evidence,):
            assert cell.text is None
            assert sheet.crop(cell.box).convert("RGBA").tobytes() == cell.rgba
    with pytest.raises(ValueError):
        vertical(sheet, items, [0, 0])


def test_anonymous_blank():
    a = Image.new("RGBA", (180, 210), (6, 1, 0, 0))
    its = [Item(0.7, "column", (80, 5, 98, 37))]
    answer = vertical(a, its, (0,))[0]
    assert not len(answer.letters)
    assert vertical(a, its, ()) == ()


def test_runs_equal_all_collapsed_histories():
    gen = torch.Generator().manual_seed(418)
    for length in range(1, 7):
        lp = torch.randn((length, 4), generator=gen, dtype=torch.float64).log_softmax(-1)
        scores = torch.zeros(3, dtype=torch.double)
        for seq in product(range(4), repeat=length):
            chars = [v for k, v in enumerate(seq) if v and (k == 0 or v != seq[k - 1])]
            if len(chars) == 1:
                scores[chars[0] - 1] += sum(lp[j, v] for j, v in enumerate(seq)).exp()
        torch.testing.assert_close(conditional(lp), scores / scores.sum())
        torch.testing.assert_close(single_logmass(lp).exp(), scores)


def test_coupling_bound_not_addition():
    p = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    assert intervals(p).sum() == 2
    assert intervals(p.sum(-1, keepdim=True)).item() == 3
    with pytest.raises(ValueError):
        intervals(p[0])


def test_ordered_expansion_is_a_posterior_interval():
    g = torch.Generator().manual_seed(7884)

    def rnd(*sizes):
        return torch.randn(sizes, generator=g, dtype=torch.double)

    expanded = []
    for depth in (1, 4, 13):
        for strength in (0.25, 1, 7, 40):
            gate = rnd(13, depth)
            groups = rnd(13, depth, 17) * strength
            query = rnd(13, depth, 5)
            bank = rnd(17, 7, 5)
            local = torch.einsum("bth,gsh->btgs", query, bank).log_softmax(-1)
            lp = (groups.log_softmax(-1).unsqueeze(-1) + local).flatten(2)
            a = torch.cat([gate[..., None], lp], -1).log_softmax(-1)
            q = single_logmass(a).softmax(-1)
            for tol in (0.0, 0.005, 0.5):
                out = letter_bounds((gate, groups, query), bank, tol, first=1)
                for i, r in enumerate(out):
                    assert r.code == int(q[i].argmax())
                    assert r.low - 2.0e-12 <= float(q[i, r.code]) <= r.high + 2.0e-12
                    assert r.high - r.low <= tol + 2.0e-12
                    expanded.append(r.groups)
    assert min(expanded) == 1 and max(expanded) == 17


def test_large_odds_ties_and_zero_event():
    gate = torch.tensor([[-900.0, -900.0], [900.0, 900.0], [0.0, 0.0]])
    dummy = torch.zeros((3, 2, 5))
    out = letter_bounds((gate, dummy, dummy), torch.zeros((5, 2, 5)), first=1)
    assert [r.code for r in out] == [0, 0, 0] and all(r.groups == 5 for r in out)
    assert all(abs(r.low - 0.1) < 1e-12 for r in out)
    with pytest.raises(ValueError):
        conditional(torch.tensor([[0.0, -np.inf, -np.inf]]))
