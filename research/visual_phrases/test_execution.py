from PIL import Image
import numpy as np
import torch

from equisymbol.phrase_reader import Reader
from equisymbol.phrase_execution import Execution, layout
from equisymbol.phrase_runs import Lexicon
from equisymbol.phrase_system import Observed
from equisymbol.reading_session import _Fixed
from radial.stream_folio import Folio, Glyph


def test_addresses():
    d = Lexicon([(), (), (), (), (1,), (2,), (1, 2, 3)], [0, 0, 0, -50, -2, -4, -3])
    torch.manual_seed(2201)
    net = Reader(7).eval().requires_grad_(False)
    path = Execution(net, d)
    for n in (2, 17, 512, 960):
        symbols = np.arange(n) % 5
        detail = np.zeros((n, 18), np.float32)
        optics = torch.randn(n, 384)
        a, b, p, length = path(symbols, optics, detail, 1)
        assert 0 <= a < b <= n - 1 and 0 < p <= 1 and 1 <= b - a <= 96
        t, w = layout(n, length)
        assert t >= n and w >= length


def test_blind():
    def mark(i):
        return Glyph.from_image(Image.new("L", (16, 16), i))

    page = Folio((mark(15), mark(22)))
    working = Folio((mark(15), mark(29)))
    q = Folio((mark(1),))
    raw = Observed(
        _Fixed(page, working),
        q,
        torch.ones(1, 384),
        torch.ones(2, 384),
        np.ones((3, 18)),
        np.array([4, 5, 6]),
    )

    def audit(keys, rows, description, size):
        assert keys.tolist() == [0, 5, 6] and size == 1
        assert rows[0].count_nonzero() == 0 and rows[1:].min() == 1
        assert np.all(description[:, :8] == 1) and np.all(description[:, 8:] == 0)
        return 1, 2, 0.4, 3

    reply = raw.answer(audit, erase=True)
    assert reply.left == 1 and reply.right == 2
    assert reply.evidence.cells == page.cells[1:] and reply.visual.cells == working.cells[1:]
    assert np.all(raw.structure == 1) and raw.head.min() == 1 and raw.keys[0] == 4
