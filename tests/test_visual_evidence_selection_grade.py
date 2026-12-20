from types import SimpleNamespace
from PIL import Image
import pytest

from equisymbol.visual_dialogue import glance, volume, ink
from research.visual_evidence_selection import grade as g
from radial.stream_folio import Glyph


def test_modes_and_unambiguous_numerals():
    reply = SimpleNamespace(complete=True, text=" 3\n", stop="stop", feedback=(3, 0))
    assert g.mark(3, reply, True)["correct"]
    assert not g.mark(3, reply, False)["correct"]
    reply.text = "３"
    assert not g.mark(3, reply, True)["correct"]
    assert g.mark("3", reply, True)["correct"]
    reply.complete = False
    assert not g.mark("3", reply, True)["correct"]
    assert g.mark(1, None, True)["missing"]


def test_pixels_checked_before_grading():
    rows = []
    for i, k in enumerate(("Reading", "Origin", "Other")):
        cell = Image.new("RGB", (120, 65 + i * 18), (25 * i, 20, 251))
        rows.append(volume.Slot(k, k, Glyph.from_image(cell), ({"field": k},)))
    image = volume.Table("Sample", tuple(rows)).render()[0]
    lines = glance.detect(image)
    turns = {}
    for m in ("focus", "shifted"):
        picked = glance.select(image, lines, [1, -2, 3], displace=int(m == "shifted"))
        turns[m] = dict(
            select=picked.record(), fixation="q", source=ink.visual_hash(picked.view)
        )
    record = dict(source=ink.visual_hash(image), turns=turns)
    record = g.c.orjson.loads(g.c.orjson.dumps(record))
    arguments = (image, record, [0, 2], {"focus": "q", "shifted": "q"})
    kept = g.verify(*arguments)
    assert kept["focus"]["only"] and not kept["shifted"]["all"]
    assert kept["focus"]["taken"] == kept["shifted"]["taken"] == 2
    record["turns"]["shifted"]["source"] = turns["focus"]["source"]
    with pytest.raises(AssertionError):
        g.verify(*arguments)


def test_paired_draws_use_entries_and_require_both_controls():
    rows = []
    for i in range(12):
        for j in range(4):
            scores = {}
            for mode in ("full", "focus", "other"):
                ok = mode != "full"
                scores[mode] = dict(
                    correct=ok,
                    visible=ok,
                    positions=4,
                    missing=False,
                    complete=True,
                    decisions=3,
                    cap=False,
                )
            rows.append(
                dict(
                    task="field",
                    rank=i,
                    view=("typed", "picture")[j % 2],
                    language=("en", "zh")[j // 2],
                    pool="word",
                    kind="type",
                    label="label",
                    right_page=True,
                    scores=scores,
                    retained={},
                )
            )
    res = g.report(rows)
    assert res["consistent"] == {"full": 0, "focus": 12, "other": 12}
    assert res["comparisons"]["full"]["observations"]["interval"] == [1.0, 1.0]
    assert not res["passes"]
    for q in rows:
        q["scores"]["other"]["correct"] = False
    assert g.report(rows)["passes"]
    rows.pop()
    with pytest.raises(AssertionError):
        g.report(rows)
