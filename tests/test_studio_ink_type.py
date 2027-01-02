"""No question labels, teacher or language weights in these address checks."""

from threading import RLock
from types import SimpleNamespace
from PIL import Image
import pytest
from radial.ilm.tokens import vocabulary
from equisymbol.studio_ink import desk, typeset, strip
from equisymbol.letter_parts.port import show_pair
from equisymbol.paired_stream import PairedStrip


@pytest.fixture
def unit():
    return desk.Studio(SimpleNamespace(writer=None, lock=RLock()))


@pytest.mark.parametrize(
    "x",
    [
        "原貌：臺灣圖書館Ａ座。",
        "① ㍿\nA    B。Å",
        "北站的接驳车几点出发？",
        "München, Hà Nội, Fuß, ₺, Ω.",
        "樊 𰻞 龘 𓁺 𒀸 🔥",
    ],
)
def test_kinds(x, unit, tmp_path):
    r = unit.submit(x, "read")
    ids = vocabulary().encode(x)
    p = tmp_path / "script.txt"
    p.write_bytes(x.encode())
    assert r.report["typing"]["page"]["entered"] == len(x) == r.source.record["count"]
    for alt in (p, ids, r.reply.eqr, r.reply.proposed.payload):
        second = unit.submit(alt, "read")
        assert second.reply.eqr == r.reply.eqr and second.source.text == r.source.text


def test_outlines(unit):
    raw = "𓁺𒀸𓁺"
    for ch in set(raw):
        if typeset.physical(ch) is None:
            pytest.skip("Install the two pinned historical fonts")
    result = unit.submit(raw, "read")
    assert result.reply.text == "\ufffc" * 3
    assert (
        result.reply.record["anonymous"] == 3
        and result.reply.proposed.description["ids"] is None
    )
    assert result.report["typing"]["page"]["codes"] == 0
    a, b, c = PairedStrip.loads(result.source.eqr).reading.cells
    assert a == c and a != b and all(v.text is None for v in [a, b, c])
    assert strip.with_drawings("{1}𒀸{1}", [a.original()]) == result.source.eqr
    assert (
        strip.interval(result.source.eqr, 1, 2).eqr
        == unit.submit("𒀸", "read").source.eqr
    )


def test_clashing_shapes(monkeypatch, unit):
    from radial.stream_folio import Glyph

    g = Glyph.from_image(Image.new("RGB", (16, 32), "navy"))
    monkeypatch.setattr(typeset, "physical", lambda c: g)
    data = unit.submit("𓁺𒀸𓁺", "read")
    assert (
        data.report["typing"]["page"]["collisions"] == 1
        and data.reply.text == "\ufffc" * 3
    )


def test_explicit_escapes_and_normalization(unit):
    x = "\U0010ffff"
    r = unit.submit(x, "read")
    assert r.report["typing"]["page"]["codes"] == 1 and r.reply.text == x
    other = show_pair(typeset.literal("株式").eqr, "model", None)
    assert typeset.describe("㍿", other, False)["normalized"]
    with pytest.raises(ValueError):
        typeset.describe("㍿", other, True)
    with pytest.raises(ValueError):
        unit.submit("a" * 4097, "read")
    with pytest.raises(ValueError):
        unit.submit([False], "read")
