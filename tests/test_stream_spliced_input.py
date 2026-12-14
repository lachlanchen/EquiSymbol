from types import SimpleNamespace
import pytest
from PIL import Image
from radial.stream_spliced_input import join, Splicer
from radial import stream_canvas_desk as chunks
from radial.stream_one_sign import AutoInput
from radial.stream_folio import Folio, Glyph, png


def mark(j, wh=(23, 19)):
    return Glyph.from_image(Image.new("RGBA", wh, (j, 20, 0, 0)))


def frame(*cells):
    return chunks.package(Folio(tuple(cells)))["frames"]


def test_one_and_two_insertions_never_treat_ufffc_as_identifier():
    used = []

    def words(x):
        used.append(x)
        return Folio(tuple(mark(3) for _ in x))

    a, b = mark(12), mark(14)
    page, spans = join(["X\ufffc", frame(a), "", frame(b, a), "?"], words)
    assert spans == [(0, 2), (2, 3), (3, 3), (3, 5), (5, 6)]
    assert page.cells == (mark(3), mark(3), a, b, a, mark(3))
    assert used == ["X\ufffc", "?"]
    assert chunks.receive(frame(*page.cells)) == page


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [""],
        ["", "word", ""],
        ["", ["xxx"], ""],
        ["", {"name": "Z"}, ""],
        ["", [], ""],
        ["", "", "", ""],
    ],
)
def test_bad_turn(bad):
    with pytest.raises(ValueError):
        join(bad, None)


def test_command_unknown_and_reopen(tmp_path):
    from radial.see_glyphs import run

    raw = png(mark(37).original())
    key = tmp_path / "unknown.png"
    key.write_bytes(raw)
    fake = SimpleNamespace(threshold=0.8, probability=lambda x: 0.88, weight_sha="fixture")
    reader = AutoInput(fake)
    a = run(
        reader,
        [("--text", "字"), ("--image", key), ("--text", "?")],
        tmp_path / "a",
        individual=True,
        packet=True,
    )
    assert a["cells"] == 3 and (tmp_path / "a/glyph-0001.png").read_bytes() == raw
    for k in ("eqg", "html"):
        b = run(reader, [("--stream", tmp_path / "a" / ("input." + k))], tmp_path / k)
        assert a["visual"] == b["visual"]
    with pytest.raises(FileExistsError):
        run(reader, [("--text", "x")], tmp_path / "a")


def test_mixed_budget_and_input_names():
    im = mark(1, (1160, 1000))
    fields = ["", frame(im), "", frame(im), ""]
    with pytest.raises(ValueError):
        join(fields, None)
    fake = SimpleNamespace(threshold=0.9, probability=lambda x: 0.99, weight_sha="fixture")
    reader = Splicer(None, AutoInput(fake))
    raw = png(mark(3).original())
    request = dict(op="written", step="photo", kind="photo", file=chunks.data(raw))
    with pytest.raises(ValueError):
        reader.handle(dict(**request, caption="a"))
    run = reader.handle(request)
    assert run["capture"]["mode"] == "whole"
    a = reader.handle(
        dict(op="written", step="weave", kind="type", fields=["", run["page"]["frames"], ""])
    )
    assert chunks.receive(a["page"]["frames"]).cells == (mark(3),)
