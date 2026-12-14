"""Fresh, unfitted weights exercise the command's public interface."""

from base64 import b64encode
import json

import pytest
import torch
from PIL import Image
from radial import write_whole_ink as app, write_cursive as common
from radial.stream_folio import png
from radial.stream_whole_ink import Writer
from radial.stream_picture_check import pack
from radial.stream_ink_sheet import unpack


@pytest.fixture
def fresh(monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(1708)
    atlas = torch.randint(256, (706, 256), dtype=torch.uint8)
    model = Writer(atlas).eval().requires_grad_(False)
    table = app.Unique(atlas, torch.arange(len(atlas), dtype=torch.int32) + 0x4700)
    monkeypatch.setattr(app.Unique, "load", lambda *a, **kw: table)
    settings = dict(atlas="fixture", parameters=model.sizes(), selected=dict(weights="none"))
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
        folder,
        "--question",
        question,
        "--source",
        "123青",
        "--prefix",
        prefix,
        "--read",
        "--unique",
        "--packet",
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
        monkeypatch.setattr(common, k, closed)
    monkeypatch.setattr(app.Unique, "load", closed)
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
        ("--question", "hi", "--unique"),
        ("--question", "hi", "--read", "--unique", "--minimum", "0"),
        (),
    ],
)
def test_rejects_invalid_options(tmp_path, args):
    with pytest.raises(ValueError):
        call(tmp_path / "invalid", *args)


def test_unrecognized_keeps_a_hole():
    a = torch.randint(256, (3, 256), dtype=torch.uint8)
    index = app.Unique(a[:2], torch.tensor([0x2F800, -1], dtype=torch.int32))
    bytes_ = pack(a.unsqueeze(0))
    assert index.project(bytes_) == (chr(0x2F800), None, None)
    out = index.read(bytes_)
    assert out.suggestions(0.1) == (chr(0x2F800), None, None)
    assert out.scalar == (0x2F800, 0xFFFC, 0xFFFC)
    with pytest.raises(ValueError, match="Duplicate"):
        app.Unique(a[[0, 0]], torch.tensor([65, 0x410], dtype=torch.int32))
    for improper in [-2, 0xD800, 0x110000]:
        with pytest.raises(ValueError, match="Invalid"):
            app.Unique(a[:1], torch.tensor([improper], dtype=torch.int32))


def test_binding_and_unseen_paths(fresh):
    with pytest.raises(ValueError, match="interpreter"):
        fresh.read(b"test")
    from research import emit_stream_whole_ink, read_stream_whole_ink

    assert emit_stream_whole_ink.folder("whole").parts[-2:] == ("whole-ink", "generation")
    assert read_stream_whole_ink.READERS == ("teacher", "unique")
