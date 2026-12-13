"""A title label cannot turn a pasted photograph into an attributed plate."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import hashlib

import pytest
from PIL import Image
from radial.stream_actions import Alphabet, Spellings
from radial.stream_codec import StreamCodec
from radial.stream_dialogue_binding import display
from radial.stream_edition import CAPTIONS
from radial.stream_folio import Folio, png
from radial.stream_raster import Tiles
from radial.stream_shelf import Page
from radial.stream_source_evidence import examine
from radial.stream_tape import Joint


@pytest.fixture(scope="module")
def joint():
    return Joint(
        Alphabet.native(
            Spellings(Tiles.load()), StreamCodec.load(Path("models/glyph-stream/bytes.json"))
        )
    )


def book(repeated=False):
    a = png(Image.new("RGBA", (4, 3), (9, 8, 7, 0)))
    b = a if repeated else png(Image.new("RGBA", (4, 3), (6, 8, 7, 0)))
    pictures = (a, b)
    page = Page(
        "A",
        (),
        tuple(
            dict(c="A", stage=v, index=j, sha=hashlib.sha256(pictures[j]).hexdigest())
            for j, v in enumerate(("seal", "oracle"))
        ),
        "123",
    )
    return SimpleNamespace(
        lookup=lambda head: page if head == "A" else None, picture=lambda item: pictures[item["index"]]
    ), page


def replace_one(f, j, g):
    return Folio(f.cells[:j] + (g,) + f.cells[j + 1 :])


@pytest.mark.parametrize("layout", ["intact", "reverse", "substitute"])
def test_reordering_and_slot_identity(joint, layout):
    shelf, page = book()
    v = display(joint, shelf, page, layout)
    fields = [replace(g, text="X") for g in v.surface.cells]
    result = examine(joint, shelf, Folio(tuple(fields)), v.originals)
    changed = layout == "substitute"
    assert result["status"] == ("changed" if changed else "identical")
    assert result["reverse"] == (layout == "reverse")
    assert [z["stages"] for z in result["outputs"]] == [
        [CAPTIONS[x]] for x in (("seal", "oracle") if layout != "intact" else ("oracle", "seal"))
    ]
    assert all(x["identical"] != changed for x in result["slots"])
    assert [x["input"] for x in result["outputs"]] == [[x["index"]] for x in result["slots"]]


def test_nonvisible_ink_change_and_changed_code(joint):
    shelf, page = book()
    v = display(joint, shelf, page)
    g = v.surface.cells[-1]
    new = replace(g, rgba=b"\xff" + g.rgba[1:])
    other = replace_one(v.surface, len(v.surface) - 1, new)
    result = examine(joint, shelf, other, Folio((new,)))
    assert result["status"] == "changed"
    assert result["slots"][-1]["identical"] is False
    assert result["outputs"][0]["stages"] == []
    for i in (0, 1, 3, len(other) - 2):
        altered = replace_one(other, i, replace(joint.alphabet.spelling.cell("Z"), text="A"))
        assert examine(joint, shelf, altered, v.originals)["status"] == "unverified"
    assert examine(joint, None, v.surface, v.originals)["status"] == "unverified"
    assert examine(joint, shelf, Folio(v.surface.cells[:-1]), v.originals)["status"] == "unverified"
    assert examine(joint, shelf, Folio(v.surface.cells + (new,)), v.originals)["status"] == "unverified"


def test_do_not_invent_one_unique_source(joint):
    shelf, page = book(True)
    v = display(joint, shelf, page)
    r = examine(joint, shelf, v.surface, v.originals)
    assert r["status"] == "identical"
    assert len(r["outputs"]) == 2
    assert r["outputs"][0]["stages"] == [CAPTIONS["oracle"], CAPTIONS["seal"]]
    assert r["outputs"][0]["input"] == [x["index"] for x in r["slots"]]
