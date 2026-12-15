"""Exercise the published reader and address code with label-free, edited and mixed inputs."""

from dataclasses import replace
from PIL import Image, ImageDraw
import numpy as np
import pytest
from radial.ilm.language import Model, Lens, Copy, Reply
from radial.stream_token_marks import Pieces
from radial.stream_scroll import Address
from radial.stream_folio import Glyph, Folio


def mark(i=0):
    return Glyph(2, 1, bytes([128, 64, 32, 255, 22, 33, i, 0]), text="X")


def pick(tape, left, length):
    a = Address(left, length)
    return Copy(tape.fingerprint, a.pack(), a.cells(tape.cells).fingerprint)


def test_mix():
    m = Model()
    p = Pieces.external([b"\xe5", b"\xad\x97x"])
    x = m.stream("a", p, mark(), Pieces.native([10941, 441]))
    assert x.projection.cells[:4] == ("a", "字", "x", None)
    assert x.projection.text is x.projection.tokens() is None
    assert x.projection.holes == (3,)
    assert all(g.text is None for g in x.cells)
    selection = pick(x, 1, 2)
    r = selection.apply(x)
    assert r.projection.text == "字x" and len(r.origin[0]["pieces"]) == 2
    assert m.stream(Pieces.native(r.projection.tokens())).cells == r.visual.cells
    y = x.replace(1, mark(3))
    assert x.cells[1] != y.cells[1] and y.projection.holes == (1, 3)
    assert pick(y, 2, 1).apply(y).origin[0]["scalars"] == (1, 2)
    assert pick(y, 2, 1).apply(y).origin[0]["pieces"] == [[1, 2, 3]]
    assert pick(y, 4, len(y) - 4).apply(y).projection.text == "Willow"
    assert m.stream(y, "!").cells[:-1] == y.cells
    with pytest.raises(ValueError, match="different page"):
        selection.apply(y)
    assert r.projection.text == "字x"
    assert r.visual == selection.apply(x.blind()).visual
    assert selection.apply(x.blind()).projection.text is None


def test_no_labels_needed_for_real_read_and_reentry():
    net = Model()
    q = net.stream("What is the name of the tree?")
    src = net.stream("The tree beside the pond is called Willow.")
    a = net.read(q, src)
    assert a.projection.text and a.projection.text in src.projection.text
    b = net.read(q.blind(), src.blind())
    assert a.copy == b.copy and a.visual == b.visual and b.projection.text is None
    assert net.stream(a.sheet()).visual == a.visual == net.stream(a.png()).visual
    custom = net.read(q, mark())
    assert custom.visual.cells == (mark().anonymous(),) and custom.projection.text is None
    assert net.stream(custom.png()).visual == custom.visual
    assert net.stream(custom.sheet()).cells[0].rgba == mark().rgba


def test_boxes_and_order():
    page = Image.new("RGBA", (160, 90), "white")
    for y in [9, 55]:
        for x in [10, 38, 66, 94, 122]:
            ImageDraw.Draw(page).rectangle((x, y, x + 15, y + 20), fill=(28, 10, 14, 240))
    net = Model()
    tape = net.stream(page)
    assert len(tape) == 10
    y = tape.replace(3, mark())
    origin = pick(y, 4, 1).apply(y).origin[0]
    assert page.crop(origin["box"]).tobytes() == y.cells[4].rgba
    for i in (True, 10, -1):
        with pytest.raises(ValueError):
            tape.replace(i, mark())


def test_corrections():
    tape = Model().stream("aa", mark(), "bc")
    p = pick(tape, 1, 2)
    r = p.apply(tape)
    assert r.projection.cells == ("a", None)
    bits = np.zeros(640, np.uint8)
    for i, n in zip([0, 128, 256, 384], [31, 31, 31, 63], strict=True):
        bits[i : i + n] = 1
    packet = (np.packbits(bits) ^ np.frombuffer(p.packet, dtype=np.uint8)).tobytes()
    recv = replace(p, packet=packet).apply(tape)
    assert recv.copy == p and recv.corrections == (31, 31, 31, 63)
    with pytest.raises(ValueError, match="different pixels"):
        replace(p, packet=Address(0, 1).pack()).apply(tape)


def test_writer_domain_and_no_forged_lifts():
    class W:
        def write(self, question, source, wrong=False, **kwargs):
            assert all(g.text is None for g in (*question.cells, *source.cells))
            raw = mark(42).anonymous() if wrong else source.cells[0]
            return Reply(
                Folio((raw,)), Lens((None,)), "stop", (dict(action="lift", field="source", position=0),)
            )

    net = Model(pen=W())
    assert net.write("字", "二").projection.text == "二"
    assert net.write("字", "二", project=False).projection.text is None
    with pytest.raises(ValueError, match="different source"):
        net.write("字", "二", wrong=True)


def test_cli(tmp_path):
    from radial.ilm.__main__ import parser, run
    from hashlib import sha256

    folder = tmp_path / "first"
    p = parser()
    initial = ["read", "--question", "Which?", "--source", "字", "--output", str(folder)]
    a = run(p.parse_args(initial))
    assert a["projection"]["text"] == "字" and a["cells"] == 1
    for name, digest in a["files"].items():
        assert sha256((folder / name).read_bytes()).hexdigest() == digest
    b = run(
        p.parse_args(
            [
                "read",
                "--question",
                "Which?",
                "--source-stream",
                str(folder / "answer.html"),
                "--pictures-only",
                "--output",
                str(tmp_path / "again"),
            ]
        )
    )
    assert b["files"] == a["files"] and "projection" not in b
    with pytest.raises(FileExistsError):
        run(p.parse_args(initial))
    with pytest.raises(ValueError):
        run(p.parse_args(["read", "--question", "Which?", "--output", str(tmp_path / "bad")]))
