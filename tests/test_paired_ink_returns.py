from types import SimpleNamespace as NS

from PIL import Image
import pytest
from equisymbol import paired_excerpts as p
from equisymbol.visual_dialogue import ink
from radial.stream_folio import Glyph, Folio
from radial.ilm.tokens import lexicon


@pytest.fixture(scope="module")
def printer():
    return p.Print([None, "小篆", "金文", "A"])


def scene():
    def strip(k):
        return Glyph.from_image(Image.new("L", (16, 19), k))

    return NS(
        status="ready",
        items=(
            NS(original=strip(22), strip=strip(31), reading="小篆"),
            NS(original=strip(45), strip=strip(96), reading="金文"),
        ),
    )


def test_same_address(printer):
    leaf = scene()
    r = p.Instruction(-1, ("type", "drawing"), {})
    a = p.write(r, leaf, None, printer)
    b = p.write(r, leaf, None, printer, shift=True)
    assert a.runs[0]["text"] == "金文" and b.runs[0]["text"] == "小篆"
    assert b.packet.ink.cells[-1] == a.packet.ink.cells[-1] == leaf.items[1].original
    assert a.packet.ink.cells[:2] == ink.typeset("金文").cells
    assert p.Carrier.receive(lexicon(), a.packet.payload).ink == a.packet.ink
    assert printer.read(ink.typeset("A")) is None
    assert printer.read(ink.typeset("别")) is None


def test_repeating_and_absence(printer):
    r = p.Instruction(0, ("drawing", "label"), {})
    leaf = scene()
    d = p.write(r, leaf, NS(indices=(1, 0, 1)), printer)
    assert [x["address"] for x in d.runs] == [1, 1, 0, 0, 1, 1]
    assert d.packet.ink.cells[1] == d.packet.ink.cells[-1] == leaf.items[1].strip
    assert not p.write(r, leaf, None, printer).packet
    assert len(p.write(r, leaf, NS(indices=()), printer).packet.ink) == 0
    leaf.items[0].strip = None
    assert p.write(r, leaf, NS(indices=(1, 0)), printer).packet is None
    assert (
        p.write(p.Instruction(3, r.units, {}), leaf, None, printer).status
        == "outside_column"
    )
    leaf.status = "no_plate"
    assert p.write(r, leaf, NS(indices=()), printer).status == "no_plate"


def test_only_pixels():
    text = "Define 小篆"
    t = p.question(text)
    assert p.question(t) == t
    assert p.question(p.Carrier.make(lexicon(), t)) == t
    assert (
        p.question(
            Folio(tuple(Glyph(g.width, g.height, g.rgba, text="Z") for g in t.cells))
        )
        == t
    )
    with pytest.raises(ValueError):
        p.question("A" * 257)
