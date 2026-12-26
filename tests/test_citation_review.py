"""Exercise the assessment on visible letters and original shapes. No evaluation pages."""

import json
from pathlib import Path
from PIL import Image
import pytest

from radial.stream_folio import Folio, Glyph
from equisymbol.visual_dialogue import (
    print_run,
    ink,
    volume,
    glyph_citations as gc,
    surface,
)
from research.glyph_citations import grade, mask, review, recount
from research.visual_dialogue import common as c


def test_no_resampling():
    mark = Glyph.from_image(Image.new("RGBA", (137, 97), (22, 41, 57, 0)), text="A")
    line = Folio((mark, ink.LINE, mark, ink.letter("人")))
    page, boxes = print_run.proof(line, 600)
    assert boxes[1][3] <= boxes[2][1]
    assert print_run.recover(page, boxes) == line.strip_labels()
    small, pos = print_run.proof(line, 16)
    assert small.width == mark.width + 32
    assert print_run.recover(small, pos) == line.strip_labels()
    for broken in ((1, -1, 16, 16), (2, 2, 2, 2), (0, 0, page.width + 1, 1)):
        with pytest.raises(ValueError):
            print_run.recover(page, [broken])


def test_card_readings():
    ids = ["0" * 64, "1" * 64]
    case = dict(distinct=2, cards=c.digest("".join(ids)))
    correct = {
        k: dict(grade="partial", basis="Only part of the question answered.")
        for k in ids
    }
    assert review.check(case, correct) == correct
    for bad in (
        {},
        correct | {ids[0]: dict(grade="absent", basis="Missing evidence.")},
    ):
        with pytest.raises(ValueError):
            review.check(case, bad)
    with pytest.raises(ValueError):
        json.loads('{"a":1,"a":2}', object_pairs_hook=review.unique)


def test_thresholds_and_erasures():
    def metric(hit):
        return dict(
            whole=hit,
            page=True,
            available=True,
            stop="stop",
            two=True,
            unordered=True,
            exact=hit,
            indices=hit,
            wording=True,
            malformed=False,
            letters=16,
            valid=True,
        )

    rows = []
    for i in range(32):
        row = dict(index=i, pool="word", turns=[])
        for j in range(2):
            methods = {}
            for k in ("ink", "original"):
                actual = metric(i < 16 if k == "ink" else i < 8)
                if i < 8:
                    actual.update(meaning="whole" if not j else "partial", joint=not j)
                methods[k] = dict(
                    actual=actual, supplied=metric(True), moved=metric(i < 8)
                )
            row["turns"].append(
                dict(
                    title_valid=True,
                    title_stop="close",
                    spelling=True,
                    lookup_spelling=True,
                    opened=True,
                    page=True,
                    status="opened",
                    methods=methods,
                )
            )
        rows.append(row)
    scores, d = grade.aggregate(rows + [r | dict(pool="sign") for r in rows])
    assert d["improvement"] and not any(d["useful"].values())
    recount.verify_pool(rows, scores["word"])
    assert scores["word"]["methods"]["ink"]["review"]["both_joint"] == 0
    for t in rows[8]["turns"]:
        t["methods"]["ink"]["moved"] = metric(True)
    _, d = grade.aggregate(rows + [r | dict(pool="sign") for r in rows])
    assert d["useful"] == dict(ink=True, original=False)


@pytest.mark.skipif(
    not Path(".local/multimodal/base/tokenizer.json").exists(),
    reason="local vocabulary",
)
def test_page_and_stopped_answer():
    from test_visual_library import sign
    from test_inline_glyphs import drive

    page = volume.Table("Forms", tuple(sign(i, "AB"[i]) for i in range(2)))
    table, tiles = recount.cells(page)
    target = table["slots"]
    other, _ = recount.cells(page.rotated())
    for wording, end, right in (
        ("变化清晰从左到右[1] [2]", True, True),
        ("A [1] [2]", True, False),
        ("This is a test [2] [1]", True, False),
        ("This is a test [1] [2]", False, False),
    ):
        pen = gc.Pen(page)
        for code in surface.partner().joint.alphabet.encode(wording):
            pen.step(drive(code))
        if end:
            pen.step(drive(surface.STOPS[-1]))
        reply = pen.finish()
        a = dict(
            input=table,
            sites=reply.citations,
            answer=dict(record=reply.mixed.record(), packet="object"),
        )
        value = grade.receipt(table, target, a)
        assert value["whole"] == right
        assert not grade.receipt(other, target, a)["whole"]
        assert (
            recount.verify_answer(
                a, table, tiles, (table, tiles), value, lambda _: reply.mixed.packet.ink
            )
            == right
        )
        sheet = mask.board(
            ink.snapshot("Case"), page.render()[0], reply.mixed.packet.ink
        )
        assert sheet.startswith(b"\x89PNG")
    assert not grade.receipt(table, target, None)["whole"]
