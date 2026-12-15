from dataclasses import replace
from PIL import Image
import pytest
from equisymbol import ILM, Glyph, Tape, Pieces, Folio, Copy
from equisymbol.lines import Decision, Reading
from equisymbol.vision import VisualInput
from equisymbol.scene import Edit, Scene
from radial.stream_scroll_input import Document
from radial.stream_scroll import Address
from radial.stream_ink_sheet import sheet, unpack


def camera():
    calls = []
    printed = VisualInput().stream("山").cells[0]

    class Eye:
        def read(self, im, match):
            calls.append(match)
            glyph = Glyph.from_image(im)
            region = dict(
                start=0,
                stop=1,
                kind="image",
                original=0,
                boxes=[(0, 0, *im.size)],
                origins=[0],
                visual=Folio((glyph,)).fingerprint,
            )
            obs = Tape(Document((glyph,), (region,), (None,)))
            d = Decision(1, 4.0, 5.0, 0.99, 0.02, (1,) * 8, 0, 0.97, 0, False)
            return Reading(obs, (d,), (printed,))

    return calls, VisualInput(reader=Eye()), Image.new("RGB", (7, 5), (126, 9, 42))


def test_mixed_arms_have_identical_positions():
    calls, layer, im = camera()
    model = ILM(layer=layer)
    parts = Pieces.external([b"A"]), im, "x"
    scene = layer.prepare(*parts)
    assert calls == [True]
    assert len(scene) == 3
    assert model.stream(scene) is scene.working
    assert model.stream(scene).projection.cells == (None, None, None)
    assert scene.original.projection.cells == ("A", None, "x")
    assert scene.working.cells == layer.stream("A山x").cells
    citation = scene.quote(0, 3)
    assert citation.origin[0]["pieces"]
    assert citation.origin[1]["box"] == (0, 0, 7, 5)
    assert citation.origin[2]["scalars"] == (0, 1)
    assert scene.quote(1, 2).visual.cells[0] == Glyph.from_image(im)
    more = layer.prepare(scene, ".", scene)
    assert len(more) == 7 and more.quote(5, 6).origin[0]["box"] == (0, 0, 7, 5)
    assert calls == [True]


def test_copy_address_changes_with_edit():
    calls, layer, im = camera()
    scene = layer.prepare(im, "x")
    pick = Copy(scene.working.fingerprint, Address(0, 1).pack(), layer.stream("山").fingerprint)
    assert scene.restore(pick).visual.cells[0] == Glyph.from_image(im)
    reply = pick.apply(scene.working)
    assert scene.restore(reply).visual == scene.restore(pick).visual
    fixed = scene.replace(0, layer.stream("水").cells[0])
    assert isinstance(fixed.hits[0], Edit)
    assert fixed.hits[0].measured == scene.hits[0]
    with pytest.raises(ValueError):
        fixed.restore(reply)
    back = fixed.observe_again(0)
    assert back.original is scene.original and back.working.cells == back.original.cells
    assert scene.working.fingerprint == pick.source
    assert calls == [True]
    with pytest.raises(ValueError):
        scene.restore("x")
    with pytest.raises(ValueError):
        Scene(scene.original, layer.stream("Ax"), scene.hits)
    with pytest.raises(ValueError):
        replace(scene, hits=())
    with pytest.raises(ValueError):
        scene.observe_again(False)


def test_camera_subject_keeps_source_on_matched_and_unmatched():
    from equisymbol.desk import Desk

    calls, layer, im = camera()
    scene = layer.prepare(
        "Please show ",
        im,
        " with its pinyin and tone. Print a bronze inscription example, followed by a seal script example, and quote the entry for the origin in English.",
    )
    desk = Desk({"山": "A mountain."}, layer=layer)
    empty = scene.ask(desk.with_pages({}))
    located = scene.ask(desk)
    assert located.subject == empty.subject == layer.stream("山").visual
    assert empty.status == "absent" and located.status == "located"
    assert located.observed.cells[0] == Glyph.from_image(im)
    report, files = located.bundle()
    assert unpack(files["crop.html"]) == located.observed
    assert unpack(files["title.html"]) == located.subject
    assert tuple(report["camera"]["positions"][0]["box"]) == (0, 0, 7, 5)
    assert len(calls) == 1
    for kwargs in ({"maximum": 0}, {"locate_only": 1}, {"pictures_only": "yes"}):
        with pytest.raises((ValueError, TypeError)):
            scene.ask(desk, **kwargs)


def test_glyph_without_a_code():
    calls, layer, im = camera()
    raw = Glyph.from_image(im)
    scene = layer.prepare(raw, sheet(Folio((raw,))), Folio((raw,)).framed())
    assert scene.working.cells == (raw,) * 3 and scene.hits == (None,) * 3
    assert calls == []
