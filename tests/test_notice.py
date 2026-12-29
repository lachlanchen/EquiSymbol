"""Audit the offered interval, withheld payload and reversible glyph images."""

from types import SimpleNamespace
from PIL import Image
import pytest

from radial.stream_folio import Glyph, Folio
from equisymbol import paired_support
from equisymbol.reading_session import _Fixed
from equisymbol.uncertain_page import Reply
from equisymbol.document_eye import notice, desk, room
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
import ilm_client


def picture():
    first = Glyph.from_image(Image.new("RGB", (10, 14), "red"))
    raw = Image.new("RGBA", (26, 17), (55, 24, 18, 0))
    raw.putpixel((5, 7), (71, 22, 83, 110))
    other = Glyph.from_image(raw)
    return Folio((first, other, other, first))


def sample(mode="quote", approve=True):
    paper = picture()
    answer = Folio(paper.cells[1:3])
    reply = Reply(answer, answer, 1, 3, 0.5, _Fixed(paper, paper))
    test = None
    if mode == "screen":
        test = paired_support.Decision(
            approve, 0.5 if approve else 0.3, 0.5, 1, reply if approve else None
        )
    x = notice.pack(
        reply if approve else None,
        dict(source="image", question="glyphs"),
        paper,
        mode,
        test,
        dict(reader="pinned"),
    )
    wire = desk.encode(x)
    return dict(**wire, seconds=0.1)


@pytest.mark.parametrize("mode", ["screen", "quote"])
def test_reopen_both_anonymous_crops(mode):
    reply = ilm_client._checked(sample(mode))
    assert reply.complete and not reply.text
    assert reply.summary()["range"] == [1, 3]
    for terminal in ("answer", "source", "question"):
        png = Folio.read(reply.files[terminal + ".png"])
        glyph = Carrier.receive(lexicon(), reply.files[terminal + ".eqg"]).ink
        assert png == glyph
        assert png.cells == (
            picture().cells[1:3] if terminal == "answer" else picture().cells
        )


def test_abstain_really_emits_nothing():
    item = sample("screen", False)
    result = ilm_client._checked(item)
    assert not result.complete and result.stop == "withheld" and not result.picture
    assert (
        not result.text
        and not result.glyphs
        and not result.files
        and not result.summary()["range"]
    )
    item["record"]["location"] = [1, 3]
    with pytest.raises(ilm_client.ReadingError):
        ilm_client._checked(item)


@pytest.mark.parametrize(
    "key,value",
    [
        ("box", True),
        ("address", 10),
        ("length", 1),
        ("wrong-role", "quote"),
        ("score", float("nan")),
        ("group", True),
        ("accepted", False),
        ("score", 0.1),
    ],
)
def test_damaged_cut_or_gate(key, value):
    x = sample("screen")
    r = x["record"]
    if key == "box":
        r["boxes"] = [[1, 1, 2, 2], [1, 1, 2, 2]]
    elif key == "address":
        r["location"]["answer"][0] = value
    elif key == "length":
        r[key] = value
    elif key == "wrong-role":
        r["mode"] = value
    else:
        r["decision"][key] = value
    with pytest.raises(ilm_client.ReadingError):
        ilm_client._checked(x)


def test_reinserting_cleaned_marks_fails():
    t = picture()
    field = _Fixed(t, t)
    reply = Reply(Folio(t.cells[:1]), Folio(t.cells[:1]), 1, 2, 0.4, field)
    with pytest.raises(ArithmeticError):
        notice.pack(reply, {}, t, "quote", None, {})


def test_one_workspace_without_cached_document():
    class Engine:
        checker = True

        def __call__(self, page, question, mode):
            assert (page, question, mode) == ("page", "q", "screen")
            return notice.pack(
                None,
                dict(source="text", question="text"),
                None,
                mode,
                paired_support.Decision(False, 0.1, 0.5, 0, None),
                {},
            )

    app = room.Workspace(SimpleNamespace(writer=None, about={}), notices=Engine())
    app.ticket = "old"
    assert app.features()["screen"] and app.features()["quote"]
    out = app.fresh("q", page="page", mode="screen")
    assert not app.ticket and not out["files"]
    for select in [{"book": 0}, {"page": 1}]:
        with pytest.raises(ValueError):
            app.fresh("q", page="page", mode="screen", selection=select)
    assert room.options(["--workspace"]).quote and room.options(["--support"]).quote
