from dataclasses import replace
from types import SimpleNamespace as N
import json

import torch
import pytest
from PIL import Image

from radial import quote_visual_page as q
from radial.stream_unlabelled_reader import Raw
from radial.stream_folio import Folio, Glyph, png
from radial.stream_ink_sheet import unpack


def cell(k=0):
    return Glyph.from_image(Image.new("RGBA", (9, 11), (k, 33, 25, 60)))


class Reader:
    arm = "pages"
    joint = None

    def select(self, question, page, raw):
        assert raw and page.strip_labels() == page and question.strip_labels() == question
        edge = q.Edges(1, 2)
        return Raw(edge.subset(page), edge.pack(), 1, 0.44, 0.35)


def predictor():
    return q.VisualQuote(Reader(), "a", "b", "diagnostic")


def test_no_label_access():
    question = Folio((replace(cell(), text="e"),))
    source = Folio(
        tuple(
            replace(cell(k), text="x", method="layout", confidence=1.0, suggested="p") for k in range(4)
        )
    )
    answer = predictor().select(question, source)
    assert answer.pictures.cells == (cell(1), cell(2))
    assert answer == predictor().select(question.strip_labels(), source.strip_labels())
    with pytest.raises(ValueError):
        predictor().select(question, Folio((cell(),) * 960))
    with pytest.raises(ValueError):
        predictor().select(Folio(()), source)
    with pytest.raises(ValueError):
        replace(answer, coordinate=bytes(len(answer.coordinate)))
    with pytest.raises(ValueError):
        replace(answer, start=2)
    with pytest.raises(ValueError):
        replace(answer, probability=float("nan"))


def test_preserve_geometry_and_inserts():
    layer = q.GlyphInput()
    s = cell(7)
    view = N(visual=Folio((s,)), origins=(None,), boxes=((0, 0, 9, 11),))
    layer.camera = N(observe=lambda data: N(view=lambda *, regions: view, turns=0, skew=0.0))
    layer.route = "compact"
    entry = layer.inspect("前", png(s.original()), "后")
    res = predictor().select(layer("选"), entry.visual)
    row1, row2 = res.addresses(entry)
    assert row1 == dict(position=1, cell=0, part=1, box=(0, 0, 9, 11), optical=None)
    assert row2["scalars"] == (0, 1) and row2["part"] == 2
    assert res.pictures.cells[0] == s
    with pytest.raises(ValueError):
        res.addresses(layer.inspect("前", cell(20), "后"))


def test_cli_interleaves(tmp_path, monkeypatch):
    layer = q.GlyphInput()
    folder = tmp_path / "answer"
    g = tmp_path / "mark.png"
    g.write_bytes(png(cell(3).original()))

    def denied(*a, **k):
        raise AssertionError("Tried to encode a spelling")

    from radial import stream_codec

    monkeypatch.setattr(stream_codec.StreamCodec, "load", denied)
    monkeypatch.setattr(q.VisualQuote, "load", lambda *a, **k: predictor())
    monkeypatch.setattr(
        "sys.argv",
        [
            "quote",
            "--source",
            "S",
            "--source-glyph",
            str(g),
            "--question",
            "Q",
            "--source",
            "A!",
            "--output",
            str(folder),
            "--release",
            "synthetic",
        ],
    )
    q.main()
    assert unpack((folder / "answer.html").read_bytes()) == layer(cell(3), "A")
    assert "text" not in json.loads((folder / "selection.json").read_text())
    assert not (folder / "answer.eqg").exists()
    with pytest.raises(SystemExit):
        q.main()


def test_actual_vision_observation():
    torch.manual_seed(541)
    torch.set_num_threads(1)
    layer = q.GlyphInput()
    eye = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(48 * 48, 128)).eval()
    model = q.page.Quoter("pages").eval()
    app = q.VisualQuote(q.page.Reader(model, eye), "a", "b", "diagnostic")
    p = layer("Where to?")
    s = layer(cell(8), "水火 mountain", cell(2))
    ans = app.select(p, s)
    edge, ties = q.Edges.receive(ans.coordinate)
    assert not any(ties) and edge.subset(s) == ans.pictures


def test_study_serializations_with_unknown_insert():
    from research.replay_stream_quote_interface import draw, verify_record, choose
    from radial.stream_selection_base import lexicon

    app = predictor()
    model = gi = q.GlyphInput()
    _codec, joint = lexicon()
    mark = draw(13)
    assert draw(13) != draw(13 + 256)
    p = gi("先", mark, "后")
    chosen, _time = choose(app, gi("选"), p)
    out = verify_record(chosen, p, model, joint)
    assert out["visual"] == p.take([1, 2]).fingerprint
