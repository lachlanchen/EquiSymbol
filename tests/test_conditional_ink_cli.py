from pathlib import Path
from PIL import Image, ImageDraw
import pytest
import torch
from equisymbol import read_conditional_ink as app
from equisymbol.visual_dialogue import reading
from radial.ilm.tokens import vocabulary
from radial.stream_folio import png


def test_user_inputs_and_saved_strokes(tmp_path, monkeypatch):
    torch.manual_seed(457)
    photo = Image.new("RGB", (200, 100), "white")
    ImageDraw.Draw(photo).text((37, 20), "Lily", fill="black")
    model = app.Reader(app.network.Model().eval(), "test")
    req = "请找出图中的名字"
    p = tmp_path / "pic.png"
    p.write_bytes(png(photo))
    page = model.open(photo)
    one = page.ask(req)
    out = tmp_path / "issued"
    mark = one.save(out)
    q = reading.opaque((out / "question.eqg").read_bytes())
    a = reading.opaque((out / "answer.eqg").read_bytes())
    assert a.cells[0].digest == mark["glyph"]
    assert mark["selected"] == "question"
    assert (
        a.cells[0].original().tobytes()
        == photo.crop(mark["box"]).convert("RGBA").tobytes()
    )
    assert page.ask(q).report == one.report
    assert page.ask(app.Pieces.native(vocabulary().encode(req))).report == one.report
    assert page.ask(q, answer=a).report["selected"] == "corrected"
    assert page.ask(q, answer="Lily").report["answer_visible"]
    for blank in (app.Folio(()), Image.new("L", (20, 9), "white")):
        neutral = page.ask(q, answer=blank)
        assert not neutral.report["answer_visible"] and neutral.glyph == one.glyph
    assert page.ask(png(photo)).question.cells[0].original().size == photo.size
    monkeypatch.setattr(app.Reader, "load", lambda x: model)
    app.main(
        [
            "--glyphs",
            str(out / "question.eqg"),
            "--page",
            str(p),
            "--out",
            str(tmp_path / "repeat"),
        ]
    )
    assert (tmp_path / "repeat" / "answer.eqg").read_bytes() == (
        out / "answer.eqg"
    ).read_bytes()
    assert app.page_image(a).size == one.glyph.original().size
    with pytest.raises(FileExistsError):
        one.save(out)
    with pytest.raises(ValueError, match="Blank"):
        page.ask(Image.new("RGB", (300, 100), "white"))


def test_oversized_or_invalid():
    with pytest.raises(ValueError):
        app.input_image(Image.new("L", (3, 3)), 8)
    with pytest.raises(ValueError):
        app.input_image(Path("photo"))
