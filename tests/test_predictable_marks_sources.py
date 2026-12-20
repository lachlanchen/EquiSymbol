from zipfile import ZipFile
import pytest
from PIL import Image
from research.predictable_marks import sources as s
from equisymbol.visual_dialogue import ink, mixed, reading
from radial.stream_folio import Glyph, png


def test_donor_skips_same_pixels_and_wraps():
    rows = [dict(group=g) for g in "aabbca"]
    assert [s.donor(rows, i) for i in range(6)] == [2, 2, 4, 4, 5, 2]
    with pytest.raises(ValueError):
        s.donor(rows[:2], 0)


def test_image_before_question(tmp_path):
    raw = [png(Image.new("RGB", (30, 20), color)) for color in ("red", "blue")]
    rows = [
        dict(
            group=ink.visual_hash(ink.photo(b)),
            category="human",
            question="q",
            text="占比多少？",
            photo=s.c.digest(b),
            raw=b,
        )
        for b in raw
    ]
    records = list(s.charts(rows, tmp_path, {r["group"]: set() for r in rows}))
    with ZipFile(tmp_path / s.PACKETS.name) as z:
        assert len(z.namelist()) == 2
        for i, record in enumerate(records):
            for k, expected in (("original", i), ("donor", 1 - i)):
                v = reading.restore({"glyphs.eqg": z.read(record[k]["sha"] + ".eqg")})
                im, text = mixed.runs(v)
                assert (
                    isinstance(im, Glyph)
                    and ink.visual_hash(mixed.rectangle(im)) == rows[expected]["group"]
                )
                assert text == rows[i]["text"] + s.CALL


def test_overlap_cannot_move_boundary(tmp_path):
    pictures = [
        (dict(task="book", id=i, group=str(i)), Image.new("RGB", (17, 12), (i, 4, 3)))
        for i in range(11)
    ]
    got = list(s.reserve(pictures, {"3", "10"}, tmp_path))
    assert len(got) == 11 and got[3]["blocked"] and got[10]["blocked"]
    assert sum(g["split"] == "check" for g in got) == 2
    assert s.stats(got)["book"] == dict(
        requested=512, found=11, excluded=2, training=8, held=1
    )
    with ZipFile(tmp_path / s.DRAWINGS.name) as z:
        assert len(z.namelist()) == 9
