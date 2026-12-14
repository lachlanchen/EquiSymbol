from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
import torch

from radial import stream_written_page as page
from radial import stream_visible_reply as pen
from radial import stream_visible_steps as dec
from radial.stream_ink_sheet import sheet, unpack
from radial.stream_folio import Glyph, Folio
from test_stream_visible_reply import tiny


class Sensor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(48 * 48, 128, bias=False)

    def forward(self, x):
        return self.a(x.flatten(1))


def glyphs():
    raw = np.random.default_rng(987).integers(0, 256, (25, 35, 4), dtype="u1")
    gx = Glyph.from_image(Image.fromarray(raw), text="X")
    gy = Glyph.from_image(Image.fromarray(raw[:, ::-1]), text="Y")
    return Folio((gx, gy))


def action(verb, a=None, b=None, *, value=1):
    if verb == pen.LIFT:
        return dec.Event(verb, -0.1, None, a, b, -0.3, 2, None, 1)
    return dec.Event(
        verb, -0.1, bytes([value] * 256) if verb == pen.DRAW else None, None, None, None, 0, None, 0
    )


def test_lossless_return_and_pixels_only_edited_prefix():
    row = glyphs()
    painter = Sensor().eval()
    src = page.Page.query(row)
    assert src.roles == (2, 3, 0, 0, 1, 4)
    assert src.cells == row.strip_labels()
    fake = dec.Emission((action(pen.DRAW), action(pen.LIFT, 2, 3), action(pen.HALT)), "eos")
    answer = page.Answer.render(src, fake)
    assert answer.stop == "eos" and answer.cells.cells[1:] == row.strip_labels().cells
    mark = page.boundary(answer.parts)
    loaded = page.reenter(unpack(sheet(answer.cells)), mark)
    assert loaded == answer.parts
    assert not answer.lookup
    edited = Folio((page.square(bytes([12] * 256)), *answer.cells.cells[1:]))
    changes = page.reenter(edited, mark)
    a = page.feedback(painter, answer.parts, "cpu")
    b = page.feedback(painter, changes, "cpu")
    assert torch.equal(a.ink[:, 1], b.ink[:, 1]) and not torch.equal(a.ink[:, 0], b.ink[:, 0])
    source = page.observe(painter, [src], "cpu")
    stored = torch.round(source.pixels[..., 128:] * 255).byte()
    y = torch.ones((1, 2, 256), dtype=torch.uint8)
    expected = pen.display(
        stored, y, torch.tensor([[0, 1]]), torch.tensor([[0, 2]]), torch.tensor([[0, 3]])
    )
    for u, v in zip(a, expected, strict=True):
        assert torch.equal(u, v)
    with pytest.raises(ValueError):
        page.reenter(row, mark)
    with pytest.raises(ValueError):
        page.reenter(edited, dict(mark, events=[True, 2]))
    with pytest.raises(ValueError):
        page.Answer.render(src, dec.Emission((action(1, 1, 2),), "limit"))
    with pytest.raises(ValueError):
        page.Page((row.cells[0],))
    assert page.reenter(row)[0].cells.cells[0].text is None


def test_lookup_and_readback_do_not_modify_pixels():
    src = page.Page.query(glyphs())
    response = page.Answer.render(
        src,
        dec.Emission(
            (
                action(pen.FIND),
                action(pen.LIFT, 2, 3),
                action(pen.BREAK),
                action(pen.DRAW),
                action(pen.HALT),
            ),
            "eos",
        ),
    )
    assert response.lookup
    assert src.add(response, glyphs()).roles == (2, 3, 0, 0, 1, 4, 13, 0, 0, 9, 0, 1, 5, 0, 0, 1, 4)
    assert page.reenter(response.cells, page.boundary(response.parts)) == response.parts
    original = sheet(response.cells)
    mock = SimpleNamespace(read=lambda data: SimpleNamespace(text="猫", logp=[-1.0]))
    guess = page.interpret(response, mock)
    assert guess.names == (None, None, "猫") and guess.project() == 3 * "\ufffc"
    assert guess.project(minimum=0) == 2 * "\ufffc" + "猫"
    assert original == sheet(response.cells)
    assert guess.routes == ("original", "original", "interpreted")
    assert [x["width"] for x in response.trace()] == [0, 2, 0, 1, 0]


def test_injected_ink_matches_uninterrupted_decode():
    model = tiny().eval()
    with torch.no_grad():
        model.choose.weight.zero_()
        model.choose.bias.zero_()
        model.choose.bias[0] = 5.0
    w = page.Writer(Sensor().eval(), model)
    src = page.Page.query(glyphs(), passage=glyphs())
    full = w.write(src, maximum=8)
    prefix = w.write(src, maximum=3)
    after = w.write(
        src, prefix=page.reenter(unpack(sheet(prefix.cells)), page.boundary(prefix.parts)), maximum=5
    )
    assert full.cells.cells[3:] == after.cells.cells
    assert all(c.width == c.height == 16 for c in full.cells.cells)


def test_no_interpreter_or_code_table_for_input_frames(tmp_path, monkeypatch):
    from radial import write_glyphs as command
    import json

    writer = tiny().eval()
    with torch.no_grad():
        writer.choose.weight.zero_()
        writer.choose.bias.zero_()
        writer.choose.bias[0] = 8
    model = page.Writer(Sensor().eval(), writer, dict(selected={"weights": "test"}))

    def forbidden(*a, **kw):
        raise AssertionError("Access to optional code tables")

    monkeypatch.setattr(command.Writer, "load", lambda *a, **kw: model)
    monkeypatch.setattr(command.visual.Interpreter, "load", forbidden)
    monkeypatch.setattr(command, "lexicon", forbidden)
    picture = tmp_path / "front.png"
    picture.write_bytes(glyphs().framed(columns=2))

    def predict(folder, n, *args):
        p = command.options().parse_args(
            [
                "--frames",
                str(picture),
                "--limit",
                str(n),
                "--output",
                str(folder),
                "--pictures-only",
                *map(str, args),
            ]
        )
        row = command.run(p)
        assert "view" not in row and "text" not in row and not list(folder.glob("*.eqg"))
        loaded = unpack((folder / "answer.html").read_bytes())
        assert row["sha256"] == loaded.fingerprint
        assert (
            Folio.join([(folder / "answer-000.png").read_bytes()]).strip_labels()
            == loaded.strip_labels()
        )
        assert len(json.loads((folder / "boundaries.json").read_bytes())["events"]) == n
        return loaded.strip_labels()

    first = predict(tmp_path / "original", 6)
    early = tmp_path / "early"
    front = predict(early, 2)
    suffix = predict(
        tmp_path / "after",
        4,
        "--prefix",
        early / "answer.html",
        "--boundaries",
        early / "boundaries.json",
    )
    assert first.cells == front.cells + suffix.cells


def test_invalid_prefix_and_lookup_guard(tmp_path):
    from radial import write_glyphs as command

    p = command.options()
    for arg in [["--boundaries", "a"], ["--library", "room", "--pictures-only"]]:
        params = p.parse_args(["--text", "one", "--output", str(tmp_path / "result"), *arg])
        with pytest.raises(ValueError):
            command.run(params)
    assert command.title(SimpleNamespace(lookup=False), None) is None
    raw = glyphs()
    with pytest.raises(ValueError):
        page.reenter(raw, dict(format="ink-events/1", events=["stamp", 1]))
    with pytest.raises(ValueError):
        page.reenter(raw, dict(format="ink-events/1", events=[1]))
    visit = page.Answer.render(
        page.Page.query(raw),
        dec.Emission(
            (
                action(pen.FIND),
                action(pen.LIFT, 2, 3),
                action(pen.BREAK),
                action(pen.DRAW),
                action(pen.HALT),
            ),
            "eos",
        ),
    )
    assert command.title(visit, SimpleNamespace(names=("a", "b", "c"))) == ("ab", "c")
    assert command.title(visit, SimpleNamespace(names=("a", None, "c"))) is None
