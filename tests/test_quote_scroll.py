from base64 import b64encode
import json
import numpy as np
import torch
import pytest
from PIL import Image

from radial import quote_scroll as cli
from radial.stream_scroll import Address, Winner
from radial.stream_scroll_reader import Scroll, Selector, Reader, deliver
from radial.stream_ink_sheet import unpack
from radial.stream_shaping import Shaper
from radial.stream_scroll_input import ranges


@pytest.fixture(scope="module")
def engine():
    torch.manual_seed(33)
    return Scroll(Reader(Selector("shift").eval().requires_grad_(False), compiled=False))


def test_unchanged_unknown_picture_and_absolute_address(tmp_path, monkeypatch, engine):
    monkeypatch.setattr(cli.Scroll, "load", lambda *args, **kwargs: engine)
    path = tmp_path / "unknown.png"
    data = np.random.default_rng(33).integers(0, 256, (20, 23, 4), dtype=np.uint8)
    data[:, :, 3] = 255
    Image.fromarray(data).save(path)
    dest = tmp_path / "return"
    _, opts = cli.arguments(
        [
            "--question",
            "找字",
            "--source-glyph",
            str(path),
            "--fit",
            "fixture",
            "--output",
            str(dest),
            "--packet",
        ]
    )
    assert cli.run(opts)["reading"] == dict(cells=(None,), native_ids=None, text=None)
    assert Address.receive((dest / "answer.scroll").read_bytes())[0] == Address(0, 1)
    expected = unpack((dest / "answer.html").read_bytes())
    assert expected.cells[0].rgba == data.tobytes()
    assert cli.GlyphInput().unpack((dest / "answer.eqg").read_bytes()) == expected
    doc = cli.assemble(
        cli.GlyphInput(), [("--text", "AB" * 4790), ("--glyph", str(path)), ("--text", "z")]
    )
    hit = deliver(doc.cells, Winner(Address(len(doc.cells) - 3, 3), 0.0))
    assert [p["part"] for p in doc.locate(hit)] == [0, 1, 2]
    assert doc.interpret(hit) == dict(text=None, native_ids=None, cells=("B", None, "z"))
    assert hit.visual.cells[1].rgba == expected.cells[0].rgba


def test_handoff_and_long_file(tmp_path, monkeypatch, engine):
    monkeypatch.setattr(cli.Scroll, "load", lambda *args, **kwargs: engine)
    text = "Page 1 心\n" * 630
    path = tmp_path / "book.txt"
    path.write_text(text)
    output = tmp_path / "reading"
    _, opts = cli.arguments(
        ["--question", "哪一页", "--source-file", str(path), "--fit", "fixture", "--output", str(output)]
    )
    reply = cli.run(opts)
    full = json.loads((output / "selection.json").read_text())
    assert full["windows"]["windows"] >= 6 and full["source_cells"] == len(Shaper()(text).cells)
    assert (
        "".join(text[a:b] for a, b in [x["scalars"] for x in full["addresses"]])
        == reply["reading"]["text"]
    )
    with pytest.raises(FileExistsError):
        cli.run(opts)


def test_piece_boundaries_and_multiple_parts(tmp_path):
    f = tmp_path / "tokens"
    f.write_text(json.dumps([b64encode(x).decode() for x in [b"\xe5", b"\xad\x97x"]]))
    doc = cli.assemble(cli.GlyphInput(), [("--text", "a" * 2048), ("--bytes", str(f))])
    loc = deliver(doc.cells, Winner(Address(2048, 1), 0.0))
    assert doc.interpret(loc)["text"] == "字"
    assert len(doc.locate(loc)[0]["pieces"]) == 2
    assert list(ranges("A" * 16366 + "\nBC")) == [(0, 16367), (16367, 16369)]
    with pytest.raises(ValueError):
        list(ranges("X" * 18000))
