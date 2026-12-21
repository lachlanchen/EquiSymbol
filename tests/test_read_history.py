"""The gap and fallback remain separate from direction or page selection."""

from types import SimpleNamespace as NS
import threading
from PIL import Image
import pytest
from equisymbol import read_history as public
from equisymbol.visual_dialogue import history_reader as h
from equisymbol.visual_dialogue.square_lines import Line, Cell


def example():
    cells = tuple(
        Cell(0, (j * 12, 0, j * 12 + 11, 12), ch, 1.0, 0.2, False)
        for j, ch in enumerate("火林水雨")
    )
    line = Line(0.0, cells)
    p = NS(han=[0, 1, 2], ids={"火": 1, "水": 2, "雨": 3})

    def unexpected(x, styles, arms):
        assert x == [[1, 0, 2, 3]] and styles == [False] and arms == ("meaning",)
        return {"meaning": [[2.2, 0.5, 2.3, 1.1]]}

    return (
        line,
        NS(palette=p, unexpected=unexpected),
        Image.new("RGB", (48, 13), "white"),
    )


def test_select_from_positions():
    line, ctx, im = example()
    p, point = h.located(line, ctx, im)
    assert p.name == "林" and p.reason == "context"
    assert point.record()["box"] == [12, 0, 23, 12] and point.record()["site"] == 1
    ctx.palette.ids["林"] = 4
    ctx.unexpected = lambda *a: {"meaning": [[0, 1, 2, 2]]}
    assert h.located(line, ctx, im)[0].name == "水"
    with pytest.raises(ValueError):
        h.located(Line(0.0, line.cells[:2]), ctx, im)


def test_missing_skips_all_ordering(monkeypatch):
    line, ctx, im = example()
    mock = h.Reader.__new__(h.Reader)
    src = NS(picture=lambda: im)
    mock.reader = NS(lock=threading.Lock(), compose=lambda *a: src)
    mock.heading = NS(read=lambda image: h.located(line, ctx, image))
    mock.book, mock.edition, mock.about = object(), "commons", {}
    mock.policy = "deferred"
    monkeypatch.setattr(h.base, "selected", lambda book, p: (None, None, "missing"))
    monkeypatch.setattr(h, "compare", lambda *a: pytest.fail("No need for an order"))
    r = mock.ask()
    assert (
        r.view.title.name == "林"
        and r.status == "missing"
        and r.view.order["reverse"] is None
    )
    assert not r.about["called_general"] and r.glyphs is None


def test_order_uses_the_image_alone(monkeypatch):
    line, ctx, im = example()
    mock = h.Reader.__new__(h.Reader)
    src = NS(picture=lambda: im)
    mock.reader = NS(lock=threading.Lock(), compose=lambda *a: src)
    mock.heading = NS(read=lambda image: h.located(line, ctx, image))
    table = object()
    mock.book, mock.edition, mock.about = object(), "fit", {}
    mock.caption = object()
    mock.policy = "deferred"
    monkeypatch.setattr(h.base, "selected", lambda book, p: (None, table, "opened"))

    def order(reader, image):
        assert reader is mock.reader and image is im
        return {"reverse": True}, {}

    monkeypatch.setattr(h, "compare", order)
    monkeypatch.setattr(h.chronology, "observe", lambda net, b: b)
    monkeypatch.setattr(h.chronology, "write", lambda b, source, rev: (b, source, rev))
    r = mock.ask()
    assert r.reply == (table, table, True)
    assert r.about["called_general"]


def test_options(tmp_path):
    assert public.options(["--serve"]).policy == "local"
    assert (
        public.options(
            ["--text", "今", "--out", str(tmp_path / "x"), "--policy", "deferred"]
        ).policy
        == "deferred"
    )
    for opts in (
        ["--device", "0", "--serve"],
        ["--text", "火"],
        ["--port", "1", "--serve"],
    ):
        with pytest.raises(SystemExit):
            public.options(opts)


def test_single_picture_retains_size_and_pixels():
    im = Image.new("RGB", (1151, 96), "white")
    im.putpixel((998, 78), (0, 0, 120))
    shot = h.source_of(None, [h.png(im)])
    assert shot.picture().tobytes() == im.tobytes() and shot.picture().size == im.size
    assert len(shot.glyphs) == 1
    again = h.source_of(
        NS(compose=lambda *_: h.reading.channel(shot.glyphs)), [shot.glyphs]
    )
    assert again.picture().tobytes() == im.tobytes()
