import json
from PIL import Image, ImageDraw
import pytest
import torch
from equisymbol import read_separate as app
from radial.ilm.tokens import vocabulary
from radial.stream_folio import png


def test_pair_api(tmp_path, monkeypatch):
    torch.manual_seed(465)
    photo = Image.new("RGB", (216, 93), "white")
    ImageDraw.Draw(photo).text((7, 20), "County line                1998", fill="black")
    model = app.Reader(app.ink.network.Model().eval(), "test")
    page = model.open(photo)
    ask = ("请找出地名", "When?")
    one = page.ask(*ask)
    out = tmp_path / "initial"
    trace = one.save(out)
    assert trace["mode"] == "question" and trace["separated"] is not None
    for k in ("independent", "separated"):
        file = app.reading.opaque((out / k / "both.eqg").read_bytes())
        assert len(file.cells) == 2
        for n, (cell, record) in enumerate(zip(file.cells, trace[k], strict=True), 1):
            assert cell.digest == record["glyph"]
            assert (
                cell.original().tobytes()
                == photo.crop(record["box"]).convert("RGBA").tobytes()
            )
            assert (
                cell.digest
                == app.reading.opaque((out / k / f"{n}.eqg").read_bytes())
                .cells[0]
                .digest
            )
    assert app.search.separate(*(r["box"] for r in trace["separated"]))
    q = app.reading.opaque((out / "question-1.eqg").read_bytes())
    tokens = vocabulary().encode(ask[1])
    assert page.ask(q, app.Pieces.native(tokens)).report == one.report
    assert page.ask(png(photo), q).questions[0].cells[0].original().size == photo.size
    with pytest.raises(ValueError):
        page.ask(*ask, answers=(q, None))
    assert page.ask(*ask, answers=(q, q)).report["mode"] == "corrected"
    monkeypatch.setattr(app.Reader, "load", lambda dev: model)
    (tmp_path / "in.png").write_bytes(png(photo))
    (tmp_path / "in.json").write_text(json.dumps(tokens))
    app.main(
        [
            "--page-image",
            str(tmp_path / "in.png"),
            "--first-glyphs",
            str(out / "question-1.eqg"),
            "--second-tokens",
            str(tmp_path / "in.json"),
            "--out",
            str(tmp_path / "again"),
        ]
    )
    assert json.loads((tmp_path / "again" / "reply.json").read_text()) == trace
