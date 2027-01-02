"""The passage swap and quote audit must catch plausible but unfaithful evidence."""

from io import BytesIO
from PIL import Image, ImageFont
import orjson
import pytest
from research.letter_parts import (
    replies as r,
    reopen as check,
    print_pages as pp,
    capture as pre,
)
from equisymbol.letter_parts import marks, camera
from equisymbol.paired_stream import PairedStrip
from radial.stream_folio import Folio, Glyph


def typed_or_picture(rank, face, mode):
    return dict(
        rank=str(rank),
        lang="a" if rank < 3 else "b",
        mode=mode,
        face=face,
        p=f"{mode}-{face}-page-{rank}",
        q=f"{mode}-{face}-question-{rank}",
    )


def test_cyclic():
    rows = [typed_or_picture(i, "", "typed") for i in range(6)]
    fields = [
        typed_or_picture(i, face, mode)
        for i in range(6)
        for face in pp.r.FACES
        for mode in pre.BOTH
    ] + rows
    recall = {(w["rank"], w["mode"], w["face"]): w for w in fields}
    expected = list(check.roster(rows, recall))
    assert len(expected) == 42 and list(r.schedule(fields)) == expected
    for i in range(6):
        for offset in (3, 6):
            x = expected[7 * i + offset]
            assert x["source"] == str((1, 2, 0, 4, 5, 3)[i])
            assert x["p"].endswith("page-" + x["source"]) and x["q"].endswith(
                "question-" + str(i)
            )
    with pytest.raises(ValueError):
        list(r.schedule(fields[:-1]))
    with pytest.raises(ValueError):
        list(r.schedule(fields + [fields[0]]))


def test_audit():
    bank = marks.palette()
    picture, _, _ = pp.print_field("A", ImageFont.truetype(str(marks.FONT), pp.PT))
    image = Image.open(BytesIO(picture)).convert("RGBA")
    region = camera.bands(camera.ink(image))
    assert len(region) == 1
    original = Folio((Glyph.from_image(image.crop(region[0])),))
    # Produce a deliberately wrong letter without changing the photographed A.
    reading = bank.typed("B").reading
    cap = camera.Capture(
        PairedStrip(original, reading),
        tuple(region),
        tuple(region),
        (dict(decisions=[(ord("B") - 31, 2, 4)], frames=7),),
        pre.c.digest(image.tobytes()),
        image.size,
    )
    record = orjson.loads(orjson.dumps(dict(trail=cap.metadata(), labels="B")))
    assert check.geometry(picture, cap.stream.eqr, record, bank) == 1
    with pytest.raises(AssertionError):
        check.geometry(picture, bank.typed("B").eqr, record, bank)
    record["trail"]["frames"][0]["decisions"][0][0] -= 1
    with pytest.raises(AssertionError):
        check.geometry(picture, cap.stream.eqr, record, bank)
    rec = []

    def unseen(img):
        raise camera.Unreadable("no printed row")

    stats = {"failures": 0}
    assert (
        pre.image_record(pre.c.digest(picture), picture, unseen, None, rec, stats)
        is None
    )
    assert len(rec) == 1 and rec[0]["packet"] is None and stats["failures"] == 1
