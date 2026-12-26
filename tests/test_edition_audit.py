"""The scan assessment distinguishes exact crops, order, words and stops."""

from io import BytesIO
from zipfile import ZipFile

from PIL import Image
import pytest
from test_inline_glyphs import drive
from equisymbol.visual_dialogue import (
    glyph_citations as gc,
    surface,
    ink,
    reading,
    reading_edition,
)
from equisymbol import scan_alphabet
from radial.stream_folio import Glyph, Folio
from research.reading_edition import grade, write, recount, seal, study
from research.inline_glyphs import traces
from research.visual_library import ledger
from research.scan_alphabet import grade as previous


def test_thresholds_and_order():
    camera = dict(
        turns=0,
        items=[
            dict(original=dict(box=b, digest=f"test-{i}"))
            for i, b in enumerate(((31, 21, 41, 41), (1, 2, 11, 12)))
        ],
    )
    gold = [(0, 2, 10, 12), (100, 80, 108, 91), (31, 21, 41, 31)]
    assert recount.optimum(camera, gold, (123, 94)) == ((2, 0), 1)
    assert previous.positions({"boxes": gold}, camera, (123, 94)) == {
        "test-0": 2,
        "test-1": 0,
    }
    for i in range(4):
        for box in gold:
            assert tuple(recount.rotate(box, 123, 94, i)) == previous.turn(
                box, (123, 94), i
            )
    assert not grade.result({"status": "unavailable"}, {}, [])["exact"]
    answered = {
        "status": "written",
        "aligned": [dict(digest="a"), dict(digest="b")],
        "answer": {
            "record": {
                "valid": True,
                "parts": [dict(text="甲乙ab.,cd34ef")],
                "stop": "stop",
            }
        },
    }
    assert grade.result(answered, {"a": 2, "b": 1}, [2, 1])["letters"] == 8
    assert grade.result(answered, {"a": 2, "b": 1}, [2, 1])["exact"]
    assert not grade.result(answered, {"a": 2, "b": 1}, [1, 2])["exact"]
    answered["answer"]["record"].update(valid=False, stop="cap")
    assert not grade.result(answered, {"a": 2, "b": 1}, [2, 1])["exact"]


def test_same_pixel_replay():
    page = Image.new("RGB", (400, 300), "white")
    bounds = [(30, 60, 140, 120), (210, 30, 270, 70)]
    leaves = []
    for j, b in enumerate(bounds):
        page.putpixel((b[0] + 1, b[1] + 1), (4 + j, 48, 97))
        cell = Glyph.from_image(page.crop(b), box=b)
        leaves.append(scan_alphabet.Item(cell, cell, Folio((cell,)), "金"))
    leaf = scan_alphabet.Leaf(page, 0, tuple(leaves), "ready", True)
    sh = reading_edition.printed_column(leaf, "spelling")
    restored = seal.restore(
        page, dict(camera=leaf.evidence()), "spelling", sh.describe()
    )
    assert ledger.summary(restored) == ledger.summary(sh)
    q = study.pair(1)[0]
    pen = gc.Pen(sh)
    for id in (*surface.partner().joint.alphabet.encode("A[2] [1]"), surface.STOPS[0]):
        pen.step(drive(id))
    ans = pen.finish()
    raw = BytesIO()
    with ZipFile(raw, "w") as z:
        cell = dict(
            input=ledger.summary(sh),
            answer=traces.archive(z, set(), ans.mixed),
            mode=ans.mode,
            inputs=list(ans.inputs),
            sites=[list(a) for a in ans.citations],
            photo=ink.visual_hash(reading.take(q).picture()),
            aligned=reading_edition.verify(sh, ans),
        )
    cell = study.c.orjson.loads(study.c.orjson.dumps(cell))
    with ZipFile(raw) as z:
        assert recount.emitted(z, cell, cell["input"]["slots"]) == (True, [1, 0], 1)
        assert seal.papers.decode(z, set(), cell, restored).inputs == ans.inputs
        cell["inputs"][0] = -1
        with pytest.raises(ValueError):
            seal.papers.decode(z, set(), cell, restored)


def test_geometry():
    for n in range(1, 70):
        row = dict(bounds=[(i, i * 50, 200 + i, i * 50 + 22) for i in range(n)])
        row["geometry"] = write.geometric(row["bounds"])
        recount.check_geometry(row)
    row["geometry"]["best"] += 1
    with pytest.raises(AssertionError):
        recount.check_geometry(row)
