"""Real feedback transport and joint scoring. No review references."""

from __future__ import annotations
from io import BytesIO
from zipfile import ZipFile
from pathlib import Path
import pytest
from test_visual_library import sign
from test_inline_glyphs import drive
from research.inline_glyphs import grade as g, traces as log, capture
from equisymbol.visual_dialogue import inline as m, volume as v


@pytest.mark.skipif(
    not Path(".local/multimodal/base/tokenizer.json").exists(),
    reason="Requires vocabulary",
)
def test_replay():
    table = v.Table("Field", tuple(sign(i, str(i)) for i in range(3)))
    pen = m.Pen(table)
    data = BytesIO()
    for i in [
        pen.ids.pictures[0],
        *pen.index.joint.alphabet.encode("jiā 甲𠀀"),
        pen.ids.pictures[1],
        m.prompt.END,
    ]:
        assert pen.step(drive(i)) == i
    out = pen.finish()
    seen = set()
    with ZipFile(data, "w") as z:
        record = log.archive(z, seen, out)
    with ZipFile(data) as z:
        saved = g.c.orjson.loads(g.c.orjson.dumps(record))
        found = set()
        assert log.replay(z, found, saved, table).record() == out.record()
        assert seen == found
        saved["record"]["feedback"][0] = 0
        with pytest.raises(ValueError):
            log.replay(z, set(), saved, table)


def test_parts():
    items = [dict(picture=True, mark="a"), dict(picture=False, text="two ")]
    reply = {"valid": True, "stop": "close", "parts": [{"mark": "a"}, {"text": "two "}]}
    claim = {"answer": {"record": reply}}
    assert g.grade(items, claim, True)["whole"]
    assert not g.grade(items, claim, False)["whole"]
    assert not g.grade(items, None, False)["whole"]
    assert g.grade(items[::-1], claim, True)["reordered"]
    reply["parts"][1]["text"] = "two"
    assert not g.grade(items, claim, True)["whole"]
    reply["parts"][1]["text"] = "two "
    reply.update(stop="cap", valid=False)
    assert not g.grade(items, claim, True)["whole"]


def test_pair_thresholds():
    good, bad = (
        g.grade(
            [dict(picture=False, text="A")],
            {
                "answer": {
                    "record": dict(stop="close", valid=True, parts=[dict(text=word)])
                }
            },
            True,
        )
        for word in ("A", "B")
    )
    cases = []
    for pool in ("sign", "word"):
        for i in range(50):
            turns = []
            for j in range(6):
                # One failure per mixed pair and one additional missed control.
                e = dict(
                    split=good, flat=bad if j in (0, 3) or j == 2 and i == 0 else good
                )
                q = {k: dict(actual=p, supplied=good) for k, p in e.items()}
                turns.append(dict(variant=(0, 0, 1, 1, 2, 3)[j], zh=j % 2, methods=q))
            cases.append(dict(pool=pool, family=i, kind=pool, turns=turns))
    result = g.outcomes(cases)
    assert result["superiority"] and result["criteria"]["split"]["eligible"]
    assert result["by_domain"]["sign"]["actual"]["flat"]["paired"] == 0
    assert result["by_domain"]["word"]["supplied"]["flat"]["paired"] == 100
    assert result["by_domain"]["sign"]["actual"]["split_minus_flat"]["interval"] == [
        1,
        1,
    ]


def test_partial_seal_rejected_before_fit():
    with pytest.raises(ValueError, match="Both complete"):
        capture.verify(None, None, None, {"split": "x"})
