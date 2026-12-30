"""Visual readout contracts on physical ink and every relevant rate column."""

from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from equisymbol import set_reading as law, set_reader
from research.answer_sets import emit, pictures as p


def test_columns():
    for n in (1, 5, 50, 98, 960):
        x = np.zeros((n, 96))
        x[:, 0] = 0.69 / n
        if n >= 5:
            x[: n - 2, 2] = 1.0 / (n - 2)
            x[-5:, 1] = [1e-310, 1, 2e-230, 1.0, 0.0]
        if n >= 96:
            x[0, 95] = law.TAU
        best = law.choose("a" * n, x)
        b = np.frombuffer(emit.table(x, best), "<f8")
        assert np.array_equal(b[:96], x.sum(0))
        assert np.all(
            b[:96][[i for i in range(96) if i + 1 not in best.inspected]] < law.TAU
        )
        for i, k in enumerate(best.inspected):
            assert np.array_equal(x[:, k - 1], b[96 + i * n : 96 + (i + 1) * n])


@pytest.mark.parametrize(
    ("language", "string"), [("zh", "甲乙丙丁戊己庚辛壬癸 "), ("en", "Body, book. Wj ")]
)
def test_view(language, string):
    text = string * 20
    face = p.printing.Print(language)
    image, sites = face.print(text)
    advance = p.envelope(text, face, sites)
    boxes = [[x - 1, y - 1, x + 1, y + 1] for x, y in (s.center for s in sites)]
    assert p.project(boxes + boxes[:1], advance) == list(range(len(text)))
    assert p.project(boxes[3:6], advance) == [3, 4, 5]
    assert p.project([[0, 0, 1, 1]], advance) == []
    out = BytesIO()
    with ZipFile(out, "w") as z:

        def save(blob):
            k = p.c.digest(blob)
            z.writestr(k, blob)
            return k

        src = p.paper("passage", text, face, save)
        assert src["size"] == list(image.size)
    with ZipFile(out) as z:
        for view in ("jpeg", "clean"):
            assert p.snapshot(z, src, view) == p.printing.encode(image, view)
        assert p.snapshot(z, src, "advance") == advance.tobytes()
        with pytest.raises(ValueError):
            p.snapshot(z, src, "typed")


def test_donors():
    records = [
        dict(
            id=k,
            group="g",
            question_donor=1 - k,
            passage_donor=1 - k,
            collection="x",
            passage="p" + str(k),
            question="q" + str(k),
            p=None,
            q=None,
        )
        for k in (0, 1)
    ]
    found = list(p.pairs(records))
    assert len(found) == 10
    assert [x["passage"] for x, _, _ in found][-2:] == [1, 0]
    for x, a, b in found:
        if x["mode"] == "typed":
            assert p.material(None, a, b, "typed") == (
                "p" + str(x["id"]),
                "q" + str(x["id"]),
            )
        else:
            assert p.material(None, a, b, x["mode"]) is None


def test_carriers():
    from equisymbol.article import visual

    ink = visual.paint("apple").strip_labels()
    address = law.Part(2, 7, 1.1, 0.63, 2)
    view = SimpleNamespace(photographed=False)
    x = np.zeros((10, 96))
    x[2, 4], x[3, 4] = 0.63, 0.47
    mode = law.Choice((address,), (), (address,), (5,), 1.1, 0.07)
    item = set_reader.live.Answer(ink, ink, None, 2, 7, None, address.chance, None)
    r = set_reader.Response((item,), mode, x, view, {}, 10, 4)
    pieces = []

    def save(blob):
        pieces.append(blob)
        return p.c.digest(blob)

    row = emit.response(r, save)
    assert row["items"][0]["text"] == "apple"
    assert pieces[0] == pieces[1]
    assert row["items"][0]["start"] == 2


def test_unavailable():
    class Invalid:
        def ask(self, a, b):
            raise ValueError("No writing")

    x = emit.read(Invalid(), ("a", "b"), None)
    assert x[0] is None and x[1] == "No writing" and x[2] >= 0
    assert emit.read(None, None, None) == (None, "unsupported", None)
