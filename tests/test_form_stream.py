from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

import pytest
from PIL import Image
import torch

from radial import form_reader as rd, form_ink as fi
from radial.form_selector import Selector
from radial.stream_folio import Glyph, Folio, png
from research import form_catalogues as cat, emit_form_selector as emit


class Fake:
    def __init__(self):
        self.table = {}
        self.images = self
        self.pages = []
        for n, c in enumerate("甲乙"):
            b = png(Image.new("RGBA", (21 + n * 3, 32), (n, 80, 20, 120)))
            k = sha256(b).hexdigest()
            self.table[k] = b
            self.pages.append(dict(head=c, addresses=[None, k] + [None] * 4))

    def bytes(self, k):
        return self.table[k]

    def teacher(self, item):
        return 0

    def change(self, item):
        return cat.Books.change(self, item)


def test_unencoded_cells_retained():
    books = Fake()
    board = rd.layout(books.pages)
    image = Image.new("RGBA", (13, 33), (0, 46, 83, 47))
    g = Glyph.from_image(image, text="甲")
    x = Folio((g,))
    assert board.directory.find(fi.cells(x)[0]) is None
    z = rd.Answer(0, None, (1,), True, True).return_stream(board, x, books.bytes)
    assert len(z) == 1 and z.cells[0] == g.anonymous()
    assert Folio.read(z.framed()) == z


def test_reorder_substitute_and_png():
    books = Fake()
    board = rd.layout(books.pages)
    q = fi.text_folio("look 甲乙")
    a = rd.Answer(5, 0, (1, 3), True, True)
    x = a.return_stream(board, q, books.bytes)
    assert len(x) == 4
    rotated = board.shuffle(cat.PERMUTATIONS["rotate"])
    y = rd.Answer(5, 0, (0, 2), True, True).return_stream(rotated, q, books.bytes)
    assert x == y
    donor = books.change(dict(request=[3, 1]))[-1]
    alt = board.replace(0, 1, donor)
    y = a.return_stream(alt, q, books.bytes)
    assert y.cells[2].width == 24 and x.cells[2].width == 21
    assert y.cells[2].rgba != x.cells[2].rgba
    assert x.cells[:2] == y.cells[:2] and x.cells[-1] == y.cells[-1]
    assert Folio.read(y.framed()) == y
    with pytest.raises(ValueError):
        a.return_stream(alt, q, lambda _: b"")
    with pytest.raises(ValueError):
        board.replace(0, 2, donor)


def test_emit_by_address():
    torch.set_num_threads(1)
    torch.manual_seed(8)
    books = Fake()
    model = rd.Reader(Selector())
    data = [dict(id=str(i), question=q, at=0, request=[1]) for i, q in enumerate(("甲，金文", "甲"))]
    answers = {}
    pics = BytesIO()
    totals = Counter()
    with ZipFile(pics, "w") as z:
        cells = emit.Cells(z)
        for v in cat.VIEWS:
            board = rd.layout(books.pages)
            if v == "rotate":
                board = board.shuffle(cat.PERMUTATIONS[v])
            a, b = BytesIO(), BytesIO()
            emit.collect(
                board, books, data, False, "serif", v, {"random": model}, cells, a, b, totals, Counter()
            )
            records = [json.loads(r) for r in a.getvalue().splitlines()]
            answers[v] = records
            assert len(records) == len(data)
            assert bool(b.getvalue()) == (v == "original")
            assert all(set(x["random"]) == {"logits", "pointer", "greedy", "legal"} for x in records)
        first = answers["original"]
        assert answers["rotate"][0]["random"]["logits"] == first[0]["random"]["logits"]
        assert answers["payload"][1]["fixed"]["cells"] != first[1]["fixed"]["cells"]
        assert answers["erase"][0]["fixed"]["page"] is None
        x = model.predict(rd.layout(books.pages), fi.text_folio("甲"))
        assert x.position == 0 and x.stop and x.row == 0
    with ZipFile(pics) as z:
        for filename in z.namelist():
            assert (
                Glyph.from_image(Image.open(BytesIO(z.read(filename)))).digest == filename.split(".")[0]
            )
