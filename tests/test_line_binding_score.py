"""The picture without hidden labels decides which mark has been selected."""

from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image
from radial.stream_folio import Folio, Glyph
from radial.stream_spot import Span
from research.line_binding import measure, score


class Example:
    def __init__(self, interval):
        self.interval = interval

    def select(self, tape):
        i, j = self.interval
        return Span("question", i, j, Folio(tape.cells[i:j]), 0.7, 0.1)


def reader(cells, boxes, slots, alphabet):
    picture = SimpleNamespace(
        hits=[SimpleNamespace(slot=i) for i in slots],
        working=Folio(tuple(g if i is None else alphabet[i] for g, i in zip(cells, slots, strict=True))),
        original=SimpleNamespace(cells=cells, doc=SimpleNamespace(index=[{"boxes": boxes}])),
    )
    return SimpleNamespace(read=lambda _: picture)


def tile(k):
    return Glyph.from_image(Image.new("RGB", (4, 4), (k, 0, 0)))


def test_no_text_crosses_the_camera():
    boxes = [[0, 0, 4, 4], [4, 0, 8, 4]]
    cells = [tile(7), tile(9)]
    alpha = [tile(3)]
    im = Image.new("RGB", (8, 4))
    for box, g in zip(boxes, cells, strict=True):
        im.paste(g.original(), box)
    image = BytesIO()
    im.save(image, format="PNG")
    png = image.getvalue()
    folio, obs = measure.views(reader(cells, boxes, [0, None], alpha), png)
    trusted = score.rebuild(obs, png, alpha)
    assert folio.fingerprint == trusted.fingerprint == Folio((alpha[0], cells[1])).fingerprint
    obs["raw"][0] = cells[1].digest
    with pytest.raises(AssertionError):
        score.rebuild(obs, png, alpha)


def test_shift_and_added_ink():
    original = Folio(tuple(map(tile, (3, 4, 5))))
    distorted = Folio((tile(3), tile(8), tile(4), tile(5)))
    x = [g.digest for g in original.cells]
    z = measure.record(
        distorted,
        {
            k: Example(v)
            for k, v in zip(measure.ALL, [(1, 3), (2, 3), (0, 3), (1, 2), (2, 3)], strict=True)
        },
    )
    assert score.pack(x) == original.fingerprint
    r = score.metrics(x, z["cells"], 1, 2, z["replies"])
    assert r["parent"]["over"] == r["parent"]["covers"] == 1 and not r["parent"]["matched"]
    assert r["transport"]["includes"] == r["transport"]["matched"] == 1
    assert r["damage"]["visible"] == 1 and r["damage"]["matched"] == r["damage"]["includes"] == 0
    z["replies"]["clean"]["pixels"] = "0" * 64
    with pytest.raises(AssertionError):
        score.metrics(x, z["cells"], 1, 2, z["replies"])


def test_missing_and_oversized_are_failures():
    for f in [Folio(()), Folio((tile(3),) * (measure.LIMIT + 1))]:
        q = measure.record(f, {"wrong": None})
        assert q["state"] == "outside"
        result = score.metrics([tile(3).digest], q["cells"], 0, 1, q["replies"])
        assert not any(a[k] for a in result.values() for k in ["valid", "short", "over", "matched"])
    with pytest.raises(ValueError):
        measure.files(())


def test_titles_resample_both_fonts_together():
    rows = [[[0, 0.5, 0.5, 0.5, 1]] * 8, [[1, 0.5, 1, 0.5, 0.5]] * 8]
    intervals = score.interval(rows)
    assert intervals["transport_parent"]["ci"] == [0.25, 0.25]
    assert intervals["interaction"]["ci"] == [0.0, 0.0]
    assert intervals["transport_damage"]["positive"] == 8
