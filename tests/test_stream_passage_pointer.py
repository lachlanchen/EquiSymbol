"""The image and answer channels must be independent of removable tags."""

from dataclasses import replace
from types import SimpleNamespace
import torch
import pytest
from radial.stream_passage_pointer import Reader, table, measure, Pointer, lexicon, decisions
from radial.stream_folio import Folio, Glyph


class Eye:
    device = torch.device("cpu")
    alphabet = "三B?"
    bank = torch.eye(3)

    def observe(self, sheets):
        return [
            torch.tensor(
                [
                    [c.rgba[0] / 255] * 128 + [c.rgba[1] / 255] * 128 + [c.rgba[2] / 255] * 128
                    for c in f.cells
                ]
            )
            for f in sheets
        ]

    def layer(self, x, bank, valid):
        return (x[..., ::128] @ bank.T) * 7


def single():
    return Glyph(2, 2, b"\x78\x8a\xac\xbe" * 4, text="M", suggested="Y")


def test_table_keeps_physical_shape_ignores_tags():
    x = single()
    y = replace(x, text="𠮷", suggested="H")
    z = replace(y, width=1, height=4)
    cells, ids, sizes = table([(Folio((x,)), Folio((y, z)))])
    assert cells == [x, z] and ids.tolist() == [1, 1, 2] and sizes == [1, 2]
    q = Folio((x,))
    m = measure([(q, Folio((x, y, z))), (q, q)], Eye(), "image")
    assert m.page.source.tolist() == [[1, 1, 1, 2], [1, 1, 0, 0]]
    assert m.reading == (("?", "???"), ("?", "?"))
    assert m.page.attention is None and m.windows == (0, 0)
    assert m.page.layout[0, 3, 28] == 0 and m.page.layout[0, 3, 38] == 255
    assert not torch.count_nonzero(m.page.layout[1, 2:])


def test_unlisted_picture_can_be_the_answer():
    torch.manual_seed(2153)
    _, joint = lexicon()
    model = Reader(joint, Eye(), Pointer("image").eval())
    x = single()
    f = Folio((x,))
    reply = model.select("What shape?", f)
    assert reply.score == 1 and reply.next_score is None and reply.left == 0
    g = reply.visual.cells[0]
    assert g.rgba == x.rgba and g.text is None and len(reply.edges) > 0
    assert reply.receipt()["anonymous"] == [0]
    assert model.select("What shape?", reply.packet).packet == reply.packet
    with pytest.raises(ValueError):
        model.select("?", Folio((x,) * 960))


def test_tie_and_invalid():
    scores = torch.full((2, 192 * 3), -torch.inf)
    scores[0, [96, 97, 192]] = 0
    scores[1, 2 * 96 + 1] = 2
    data = SimpleNamespace(sizes=torch.tensor([[1, 4], [2, 2]]))
    first, last = decisions(scores, data)
    assert first[0] == 0 and first[1:] == pytest.approx((1 / 3, 1 / 3))
    assert last == (1, 1, None)
    scores[1].fill_(-torch.inf)
    with pytest.raises(FloatingPointError):
        decisions(scores, data)
