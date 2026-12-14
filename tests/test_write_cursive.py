"""Fresh, unfitted weights exercise the command's public interface."""

from base64 import b64encode
import json

import pytest
import torch
from PIL import Image
from radial import write_cursive as app
from radial.stream_folio import png
from radial.stream_cursive import Cursive
from radial.stream_ink_sheet import unpack


@pytest.fixture
def fresh(monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(1708)
    model = Cursive().eval().requires_grad_(False)
    settings = dict(parameters=model.sizes(), selected=dict(weights="none"))
    writer = app.Writer(model, settings)
    monkeypatch.setattr(app.Writer, "load", lambda *args, **kwargs: writer)
    return writer


def call(dest, *args):
    return app.run(
        app.parse(["--fit", "fixture", "--limit", "3", "--output", str(dest), *map(str, args)])
    )


def closed(*args, **kwargs):
    raise AssertionError("Requested an external model, name or vocabulary")


def test_equal_transport(tmp_path, fresh):
    question = "清风 Q?"
    prefix = "old"
    page = tmp_path / "stream.json"
    page.write_text(json.dumps([b64encode(bytes([b])).decode() for b in question.encode()]))
    folder = tmp_path / "a"
    q = call(
        folder, "--question", question, "--source", "123青", "--prefix", prefix, "--read", "--packet"
    )
    b = call(tmp_path / "b", "--question-bytes", page, "--source", "123青", "--prefix", prefix)
    assert q["prior_events"] == b["prior_events"] == len(prefix)
    assert q["input"][0]["visual"] == b["input"][0]["visual"]
    assert q["sha256"] == b["sha256"] and q["end"] == b["end"]
    assert q["readout"] is not None and b["readout"] is None
    assert unpack((folder / "question.html").read_bytes()).fingerprint == q["input"][0]["visual"]
    if q["glyphs"]:
        saved = call(
            tmp_path / "c",
            "--question-stream",
            folder / "question.eqg",
            "--source",
            "123青",
            "--prefix-stream",
            folder / "answer.eqg",
            "--boundaries",
            folder / "boundaries.json",
        )
        assert saved["prior_events"] == len(
            json.loads((folder / "boundaries.json").read_text())["events"]
        )


def test_images_only(tmp_path, fresh, monkeypatch):
    mark = tmp_path / "opaque.png"
    im = Image.new("RGBA", (18, 19), (0, 0, 0, 0))
    im.putpixel((8, 8), (70, 89, 3, 170))
    mark.write_bytes(png(im))
    for k in ("lexicon", "partner_bytes", "vocabulary"):
        monkeypatch.setattr(app, k, closed)
    monkeypatch.setattr(fresh, "read", closed)
    monkeypatch.setattr(app.paper.visual.Interpreter, "load", closed)
    out = tmp_path / "output"
    r = call(out, "--question-glyph", mark, "--prefix-glyph", mark)
    assert r["prior_events"] == 1 and r["readout"] is None
    page = unpack((out / "question.html").read_bytes())
    assert page.cells[0].rgba == im.tobytes()
    path = tmp_path / "framed.png"
    path.write_bytes(page.framed())
    r2 = call(tmp_path / "output2", "--question-frame", path, "--prefix-glyph", mark)
    assert r["input"][0]["visual"] == r2["input"][0]["visual"]
    assert r2["sha256"] == r["sha256"]


@pytest.mark.parametrize(
    "args",
    [
        ("--question", "hi", "--boundaries", "missing"),
        ("--question", "hi", "--qwen-output"),
        ("--question", "hi", "--source", "abc", "--library", "fit"),
        ("--question", "hi", "--limit", "0"),
        (),
    ],
)
def test_rejects_invalid_options(tmp_path, args):
    with pytest.raises(ValueError):
        call(tmp_path / "invalid", *args)
