"""An arbitrary shape is an action, even when it has no spelling."""

from PIL import Image
import pytest
import torch
from torch.nn import functional as F
from radial.stream_folio import Folio, Glyph
from equisymbol.ink_translation.addresses import Surface, pixels
from equisymbol.phrase_ink.alphabet import Alphabet
from equisymbol.phrase_ink.model import Reader
from equisymbol.following_ink.model import Shape
from equisymbol.paired_stream import PairedStrip
from equisymbol.open_quote.pages import CAP, Pattern, Book, bind
from equisymbol.open_quote.model import Registers, Attached, simplex
from equisymbol.open_quote.pen import Pen


def mark(i, w=3):
    return Glyph.from_image(Image.new("RGBA", (w, 7), (i, 2, 18, 255)))


def packet(values, original=None):
    f = Folio(tuple(values))
    return PairedStrip(Folio(tuple(original)) if original else f, f).eqr


class Known:
    prefix = (3,)
    boundary = (4,)

    def __init__(self):
        ink = self.ink = Surface.__new__(Surface)
        ink.names = ["", "", "a", "b"]
        ink.picture = [None, None, mark(0), mark(1)]
        ink.inverse = {pixels(mark(i)): i + 2 for i in (0, 1)}
        abc = self.abc = Alphabet.__new__(Alphabet)
        abc.paths = ((), (2,), (3,))
        abc.seeds = ((0,), (1,), (2,), (3,), (4,))
        abc.count = 3
        abc.width = 5
        abc.indices = {s: i for i, s in enumerate(abc.paths)}
        abc.prefix, abc.suffix = self.prefix, self.boundary

    def compress(self, seq):
        return tuple(1 if i == 1 else self.abc.indices[(i,)] for i in seq)


def models(mode="shared"):
    torch.manual_seed(49023)
    net = Reader(
        Shape(rows=5, width=128, layers=1, heads=1, kv=1, choices=3, hidden=128)
    ).requires_grad_(False)
    table = Registers(torch.randn(128, 128) * 0.02, mode)
    return net, table


def test_all_addresses():
    book = Book(Known())
    x = tuple(mark(k + 2) for k in range(129))
    p = packet(x + x[:1])
    q = packet((x[-1], x[0], mark(1)))
    tape = book.open(p, q)
    assert len(tape.physical) == CAP and tape.overflow == 1
    ex = tape.inspect(p, q)
    assert ex.blocked() == {"page": 1, "question": 1}
    assert ex.line == book.line(ex.page, ex.question)
    assert ex.page[-1] == ex.question[1] == book.first
    assert ex.line[0] == book.offset + CAP
    assert ex.line[-1] == book.offset + CAP + 1
    ids = tuple(range(book.first, book.first + CAP))
    out = tape.ink.packet(ids)
    assert PairedStrip.loads(out).reading.cells == x[:-1]
    assert tape.abc.recover(tape.ink, out, [1] * CAP) == list(range(3, 3 + CAP))
    assert tape.observed(p)[-2] == 1
    assert book.base.ink.names == ["", "", "a", "b"]


def test_train_order_and_stable_input():
    pattern = Pattern.allocate((4, 4, 2, 3), (3, 2), 7, {3, 4})
    assert pattern.page == (7, 7, 2, 8) and pattern.question == (8, 2)
    assert pattern.codes == {4: 7, 3: 8}
    assert bind(3, [0, 2, 3, 4]) == (0, 2, 131, 132)
    with pytest.raises(ValueError):
        Pattern.allocate((2,), (3,), 7, {4})
    book = Book(Known())
    a, b = mark(8), mark(8, 4)
    p = packet([a, b, a])
    q = packet([b])
    assert book.open(p, q).inspect(p, q).page == (4, 5, 4)
    assert book.open(q, p).inspect(q, p).question == (5, 4, 5)


def test_regular_geometry():
    seed = torch.eye(128)
    with pytest.raises(ValueError):
        simplex(seed * 0)
    a, b, c = [Registers(seed, x) for x in ("frozen", "shared", "free")]
    assert a.sizes()["fitted"] == 0
    assert b.sizes()["fitted"] == 259 and c.sizes()["fitted"] == 32896
    for x, y, z in zip(a(), b(), c(), strict=True):
        assert torch.equal(x, y) and torch.equal(x, z)
    with torch.no_grad():
        b.center.add_(torch.randn(2, 128) * 0.01)
        b.radius.add_(0.05)
    distances = torch.pdist(b()[1])
    assert abs((distances.max() - distances.min()).item()) < 1e-5


def test_causal_teacher_and_learning():
    net, table = models()
    model = Attached(net, table)
    data = torch.tensor([[131, 3, 1, 132, 0], [131, 2, 4, 132, 3]])
    locations = torch.tensor([3, 8, 9])
    labels = torch.tensor([0, 3, 0])
    scores = model.teach(data, locations, torch.tensor([1, 2]))
    assert scores.shape == (3, 131)
    assert torch.isfinite(scores[0, :4]).all() and torch.isneginf(scores[0, 4:]).all()
    with torch.no_grad():
        for j, cut in enumerate(locations):
            h = model.hidden(data[cut // 5 : cut // 5 + 1, : cut % 5 + 1])[0][:, -1]
            assert torch.allclose(model.head(h)[0, :4], scores[j, :4], atol=2e-5)
        assert torch.equal(
            net.embedding(torch.tensor([3, 1, 4])),
            model.embedding(torch.tensor([131, 1, 132])),
        )
    F.cross_entropy(scores, labels).backward()
    for p in table.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    assert not any(p.grad is not None for p in net.parameters())


def test_written_drawing_replaces_exactly_and_cites():
    book = Book(Known())
    net, table = models()
    with torch.no_grad():
        table.bias.add_(4096)
    pen = Pen(book, net, table)
    a, b = mark(93), mark(235, 10)
    c = mark(180)
    query = packet([mark(0)])
    sheets = [packet([z], [c]) for z in [a, b]]
    replies = pen.batch([pen.see(x, query) for x in sheets])
    for z, x, w in zip([a, b], sheets, replies, strict=True):
        assert w["quote"] == x
        assert w["status"] == "answer" and w["text"] == "\ufffc"
        assert w["register"]["returned"] == 1
        assert w["interval"] == [0, 1]
        assert w["packet"] == packet([z])
        assert [v["action"] for v in w["decisions"]] == [3, 0]
        assert pen.see(w["packet"], query).example.page == (book.first,)
    assert replies[0]["decisions"] == replies[1]["decisions"]
    assert replies[0]["packet"] != replies[1]["packet"]


def test_corrupt_and_inactive():
    net, table = models()
    pen = Pen(Book(Known()), net, table)
    x, y = mark(12), mark(25)
    first = pen.see(packet([x, y, x]), packet([x]))
    assert first.locate([3, 0]) == [(0, 1), (2, 3)]
    assert first.locate([4, 4]) == []
    with pytest.raises(ValueError):
        first.tape.compress([6])
    with pytest.raises(ValueError):
        pen.see(first.source[:-1], packet([x]))
