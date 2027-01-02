"""Table equivariance, physical boundaries, abstention and matching contracts."""

import numpy as np
import pytest
import torch

from equisymbol.reading_tables import pattern, selector, stream
from equisymbol.reading_tables.centres import contiguous
from equisymbol.reading_tables.extent import Edges
from equisymbol.reading_tables.forms import encode
from equisymbol.paired_stream import PairedStrip
from radial.stream_folio import Glyph, Folio
from research.reading_tables.lessons import substitute
from research.reading_tables.measures import build
from research.reading_tables.fit import objective
from research.reading_tables.selection import select, shapes, table
from PIL import Image, ImageDraw


def mock(values):
    return stream.Table(
        None, stream.grid("\n".join("\t".join(x) for x in values)), None, {}
    )


GRID = [
    ["Town", "River", "Height"],
    ["Westwick", "Ebb", "105"],
    ["Point", "Tide", "99"],
]
Q = "What is the river at Westwick?"


def test_permute():
    key = (1, 0)
    base = pattern.locate(GRID, Q)
    i = base.indexes.index(key)
    modified = [[GRID[a][b] for b in (1, 2, 0)] for a in (0, 2, 1)]
    after = pattern.locate(modified, Q)
    j = after.indexes.index((2, 2))
    assert np.array_equal(base.features[i], after.features[j])
    before = pattern.compare(base, i)
    changed = pattern.compare(after, j)
    assert np.array_equal(changed.features, before.features)
    assert changed.headings == before.headings and changed.question == before.question
    assert "westwick" not in base.remove(i).lower()


def test_marks():
    z = stream.grid(" a b \tc\n子\t 一同 ")
    assert z[0][0].span == (1, 4)
    assert z[1][1].text == "一同"
    for t in ("", "a", "a\tb\nc", "\n" * 90):
        with pytest.raises(ValueError):
            stream.grid(t)


def test_wrong_question():
    assert substitute(Q, "Westwick", "Elsewhere") == "What is the river at Elsewhere?"
    assert substitute("Water at St. Anne?", "St Anne", "Ivy") == "Water at Ivy?"
    assert substitute(Q, "Westbrook", "Elsewhere") is None


def test_compiler():
    grid, standard, tag = table({"header": GRID[0], "rows": GRID[1:]})
    assert not shapes(grid, standard)
    row = {"question": Q, "sql": {"agg": 0, "sel": 1, "conds": [[0, 0, "WESTWICK"]]}}
    assert select(row, grid, standard)["at"] == [1, 0, 1]
    assert select(row, grid, [*standard, standard[1]]) == "ambiguous_key"


def test_zero_state():
    net = selector.Selector().eval()
    for p in net.parameters():
        p.data.zero_()
    model = selector.Binding(net)
    assert model.predict(mock(GRID), Q).reason == "tied_key"
    assert model.predict(mock(GRID), "?").reason == "unreadable_question"
    net.null.data.fill_(1)
    assert model.predict(mock(GRID), Q).reason == "no_key"


def test_two_losses():
    torch.manual_seed(32)
    net = selector.Selector().eval()
    inputs = [
        dict(group="fixture", request=Q, grid=GRID, label=[1, 0, 1]),
        dict(group="fixture", request="Where is Elsewhere?", grid=GRID, label=None),
    ]
    compiled, _ = build(inputs)
    vals = {k: torch.from_numpy(v) for k, v in compiled.items()}
    loss, r = objective(net, vals, slice(None))
    assert r[5] == 1 and loss > 0 and torch.isfinite(loss)
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        for p in net.parameters()
    )
    negative, _ = objective(net, vals, slice(1, None))
    assert torch.isfinite(negative)


def test_cuts():
    g = Glyph.from_image(Image.new("RGBA", (12, 22), "white"))
    piece = Folio((g,) * 4)
    seq = PairedStrip(piece, piece)
    assert list(
        contiguous([[3, 3, 15, 25], [15, 3, 27, 25], [11, 25, 23, 47], None], seq)
    ) == [[0, 1], [2]]
    with pytest.raises(ValueError):
        list(contiguous([[0, 0, 13, 22]], seq))


def test_cjk_prototypes():
    pic = Image.new("L", (22, 22))
    p = ImageDraw.Draw(pic)
    for x in range(1, 22, 4):
        p.line((x, 1, x, 21), 255, 2)
    v = encode(np.array(pic))
    ref = Edges(
        np.array([ord("平"), ord("三")]), np.array([0, 0]), np.stack([v, 255 - v])
    )
    assert np.abs((ref.matrix @ ref.matrix.T)[0, 0] - 1) < 1e-6
