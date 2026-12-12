"""No private sources needed. Synthetic pixels never enter an evaluation sample."""

from io import BytesIO
from types import SimpleNamespace

from PIL import Image
import pytest

from radial.stream_codec import StreamCodec, END
from radial.stream_raster import Tiles
from radial.stream_folio import Folio, Glyph
from radial.stream_output import output
from radial.stream_factor_code import VisualChannel
from radial.stream_actions import Alphabet, Spellings
from radial.stream_weave import Bank, Credit
from radial.stream_shelf import Page
from research.stream_legend import ASSETS
from research.stream_history_pairs import enroll, make, h, decode
from research.emit_stream_history import roll
from research.grade_stream_history import credits, statistics


class TestShelf:
    tiles = True

    @staticmethod
    def lookup(c):
        return Page(
            c,
            (
                {
                    "title": "S",
                    "source": "unihan",
                    "facts": {"Mandarin": "shān", "definition": "fixture"},
                },
                {"title": "T", "source": "glyph-origin", "facts": {"glyph origin": "record"}},
            ),
            tuple(
                dict(c=c, stage=k, source="synthetic", sha=h(bytes([v])), value=v)
                for k, v in (("oracle", 30), ("bronze", 60), ("seal", 90), ("liushutong", 20))
            ),
            "fixture-1",
        )

    @staticmethod
    def picture(z):
        b = BytesIO()
        Image.new("L", (32, 32), z["value"]).save(b, "PNG")
        return b.getvalue()


def test_first_per_family():
    b = bytes(range(128))
    row = dict(c="山", source="fixture", stage=0, sha=h(b), offset=0, size=len(b))
    records, info = enroll(
        TestShelf, [dict(row, stage=-1), row, dict(row, stage=1), dict(row, c="川")], set()
    )
    assert info == {"first": 2, "eligible": 2, "families": 1, "extra_heads": 1}
    assert len(records) == 1 and records[0]["raw"]["stage"] == 0
    item, key, pub = make(TestShelf, BytesIO(b), 1, records[0])
    assert set(pub["answer_classes"]) == {"bronze", "seal"}
    assert decode(item).size == (32, 32)
    assert key["raw"]["c"] not in item["question"]
    assert enroll(TestShelf, [row], {"fixture-1"})[0] == []
    with pytest.raises(ValueError):
        decode(dict(item, source_sha=h("different")))
    assert [v["value"] for v in roll(TestShelf.lookup("山")).pictures] == [60, 90, 20, 30]


@pytest.fixture(scope="module")
def native():
    code = StreamCodec.load(ASSETS / "bytes.json")
    return VisualChannel(Alphabet.native(Spellings(Tiles.load()), code))


def test_form_credit(native):
    wanted = [
        Glyph.from_image(Image.new("RGBA", (32, 29), x)) for x in ((20, 60, 80, 191), (20, 60, 80, 192))
    ]
    bank = Bank(Folio(tuple(wanted)), tuple(Credit("record", i) for i in range(2)))

    def hit(text, stop="eos", source=bank):
        seq = native.text(text).addresses
        s = output(native, (*seq, END) if stop == "eos" else seq, stop, bank=source)
        return credits(s.drawing.surface, s, "山", "shān", wanted)

    assert hit("山 sha\u0304n [G1-G2]")["main"]
    assert not hit("山 xshān [G1-G2]")["tone"]
    assert not hit("山 shān [G1] [G2]", "cap")["main"]
    assert not hit("山 shān [G1] [G2] [G0]")["pictures"]
    assert not hit("山 shān [G1] [G2] [G1]")["pictures"]
    assert not hit("山 shān [G1] [G2]", source=Bank.empty().include(bank.items))["pictures"]
    assert hit("山 shān [G2] [G1]")["reversed"]
    assert not hit("山 shān [G2] [G1]")["main"]


def test_paired_gate():
    good = dict(hit=True, main=True, language=True, pictures=True, key=True)
    bad = {k: False for k in good}
    rows = [
        dict(
            view="drawing",
            reader=True,
            shifted=True,
            same_addresses=False,
            photo_key=False,
            scores=dict(native=bad, stock=bad, assisted=good, moved=good),
            seconds={"stock": 1},
        )
    ] * 24
    r = statistics(rows)
    assert r["qualified"] and r["lookup_vs_photo"]["ci"] == [1.0, 1.0]
    assert r["both_pictures"] == 24 and r["pictures_vs_moved"]["ci"] == [0.0, 0.0]
    assert not statistics(rows[:23])["qualified"]


def test_no_original_key_without_sensor():
    from research.stream_history_pairs import lock

    with pytest.raises(ValueError):
        lock(None)
    assert roll(None) is None
    assert roll(SimpleNamespace(pictures=[])) is not None
