from hashlib import sha256
from itertools import product
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from equisymbol import quotation as q
from radial import stream_visible_reply as pen
from radial.stream_folio import Folio
from radial.stream_written_page import square, SOURCE, Page
from research.glyph_law.quotation import data, prepare


def test_all_overlapping_occurrences():
    for n in range(6):
        for line in product((0, 1), repeat=n):
            for k in range(1, 4):
                for question in product((0, 1), repeat=k):
                    assert list(q.occurrences(line, question)) == [
                        (start, start + k - 1)
                        for start in range(len(line))
                        if line[start : start + k] == question
                    ]
    with pytest.raises(ValueError):
        list(q.occurrences("abcdef", ""))


def cell(v):
    return square(bytes([v]) * 256)


def test_physical_answer_not_text():
    a, b = cell(71), cell(72)
    src = Folio((a, a, a, b))
    row = q.Quotation(
        Folio(
            (
                a,
                a,
            )
        ),
        src,
        Folio((a, a)),
    )
    page, occ = row.compile()
    start = page.roles.index(SOURCE) + 1
    assert occ == ((start, start + 1), (start + 1, start + 2))
    assert start == 6
    assert page == Page.query(row.question, passage=src)
    with pytest.raises(ValueError, match="do not occur"):
        q.Quotation(row.question, src, Folio((b, a))).compile()


class Manual(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(814)
        self.a = nn.Parameter(torch.randn(2, 5))
        self.b = nn.Parameter(torch.randn(2, 5, 5))

    def starts(self, m, h):
        return self.a.masked_fill(~m.cells, -torch.inf)[:, None]

    def stops(self, m, h, first):
        r = self.b[torch.arange(2)[:, None], first]
        j = torch.arange(5)[None, None, :]
        valid = (j >= first[:, :, None]) & (j <= m.last.gather(1, first)[:, :, None])
        return r.masked_fill(~valid, -1e6)


def banks():
    roles = torch.tensor([[3, 0, 0, 0, 0], [0, 0, 4, 0, 0]])
    return SimpleNamespace(cells=roles == 0, last=pen.chains(roles))


def test_mass_and_pullback_match_explicit_route_enumeration():
    h = torch.zeros(2, 1, 1)
    model = Manual()
    m = banks()
    possibilities = ([(1, 2), (2, 3), (3, 4)], [(0, 1)])
    x = q.Intervals.pack(possibilities, "cpu")
    brute = []
    for i, p in enumerate(possibilities):
        start = model.a[i, m.cells[i]].logsumexp(0)
        prob = sum(
            (
                model.a[i, u]
                - start
                + model.b[i, u, v]
                - model.b[i, u, u : m.last[i, u] + 1].logsumexp(0)
            ).exp()
            for u, v in p
        )
        brute.append(prob.log())
    closed = torch.stack(brute)
    grads = torch.autograd.grad(closed.sum(), tuple(model.parameters()))
    for block in (1, 2, 3, 11):
        t = q.log_mass(model, m, h, x, block=block)
        torch.testing.assert_close(t, closed, atol=5e-7, rtol=5e-7)
        derivative = torch.autograd.grad(t.sum(), tuple(model.parameters()))
        for measured, direct in zip(derivative, grads, strict=True):
            assert torch.isfinite(measured).all()
            torch.testing.assert_close(measured, direct, atol=5e-7, rtol=5e-7)


def test_full_legality_and_normalization():
    m = banks()
    choices = [
        [(i, j) for i, stop in enumerate(row) for j in range(i, stop + 1)] for row in m.last.tolist()
    ]
    z = q.log_mass(Manual(), m, torch.zeros(2, 1, 1), q.Intervals.pack(choices, "cpu"))
    torch.testing.assert_close(z, torch.zeros(2), atol=2e-7, rtol=1e-6)
    with pytest.raises(RuntimeError, match="crosses"):
        q.log_mass(Manual(), m, torch.zeros(2, 1, 1), q.Intervals.pack([[(1, 1)], [(1, 3)]], "cpu"))
    for group in ([], [(True, 1)], [(1, 1)] * 2, [(2, 1)], [(-1, 1)]):
        with pytest.raises(ValueError):
            q.Intervals.pack([group], "cpu")


def test_patches_change_only_existing_parameters():
    class Mini(nn.Module):
        def __init__(self):
            super().__init__()
            self.slots = nn.Linear(3, 4)
            self.start = nn.Linear(2, 3)
            self.end = nn.Linear(4, 5)
            self.length = nn.Linear(2, 7)
            self.choose = nn.Linear(3, 5)

    a, b = Mini(), Mini()
    old = b.choose.weight.detach().clone()
    params = q.freeze(a)
    assert len(params) == 8 and not a.choose.weight.requires_grad
    parent = "11" * 32
    payload = q.export(a, parent)
    digest = sha256(payload).hexdigest()
    for who, check in ((parent, "00" * 32), ("01" * 32, digest)):
        with pytest.raises(ValueError):
            q.restore(b, who, payload, check)
    q.restore(b, parent, payload, digest)
    assert torch.equal(old, b.choose.weight)
    assert all(torch.equal(p, q.address_parameters(b)[k]) for k, p in params.items())
    a.length.bias.data[0] = float("inf")
    with pytest.raises(ValueError):
        q.export(a, parent)


def test_grounded_replacements_keep_answers_distinct():
    x = data.Item("A", "i", "id1", "first?", "alp", "alp lake")
    y = data.Item("B", "j", "id2", "second?", "stream", "other stream")
    row = data.pair("zh", "separate", x, y)
    a, b, c = list(prepare.replace(row, marks=(0, 1)).views())
    assert "".join(a[0]) == "alp lake\n\nother stream"
    assert b[0] == (0, *" lake\n\nother ", 1) and b[1] == ((0,), (1,))
    assert c[0] == (1, *" lake\n\nother ", 0) and c[1] == ((1,), (0,))
    assert data.pair("zh", "separate", x, prepare.replace(y, text="alp stream")) is None
    assert data.pair("zh", "separate", x, prepare.replace(y, family="A")) is None
    assert data.pair("zh", "separate", x, prepare.replace(y, query="alp?")) is None


def test_name_and_layout_boundaries():
    k = [*range(1, 6)]
    query = prepare.positions([0, 1], k)

    def folio(s):
        return Folio(tuple(cell(x) for x in s))

    page = Page.query(folio([0, 1]), passage=folio(k))
    assert tuple(-x if x < 0 else 0 for x in query) == page.roles
    assert len(query) == len(k) + 8
    p0 = "a" * 40 + " hello"
    p1 = "b" * 40 + " cross"
    rows = [
        data.Item("A", "x", "id1", "first?", "hello", p0),
        data.Item("A", "x", "id2", "next?", "aa", p0),
        data.Item("A", "x", "id3", "which?", "a ", p0),
        data.Item("B", "y", "id4", "second?", "cross", p1),
    ]
    lessons = list(data.lessons("en", rows))
    assert [v.layout for v in lessons] == ["same", "separate", "repeat"]
