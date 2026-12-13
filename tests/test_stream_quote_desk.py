"""Browser extraction preserves source pixels even with incorrect name estimates."""

from base64 import b64decode
from dataclasses import replace
from types import SimpleNamespace as N
import json
import pytest
from radial.stream_folio import Folio, Glyph
from radial.stream_ink_sheet import unpack
from radial.stream_passage_pointer import lexicon
from radial.stream_quote_desk import attach, select
from radial.stream_quote_page import Page, INTERVAL
from radial.stream_visual_answer import output


@pytest.fixture(scope="module")
def original():
    joint = lexicon()[1]

    class Pointer:
        arm = "native"

        def predict(self, pairs, *, suppress, observe):
            ((q, p),) = pairs
            assert len(p) == 4 and all(g.method != "layout" for g in p.cells)
            carried = N(reading=[("?" * len(q), "A" * len(p))], windows=[1], missing=[])
            returned = {}
            for omit in [False, True] if suppress else [False]:
                observe(carried, None, omit)
                key = self.arm + "-suppressed" if omit else self.arm
                returned[key] = [output(joint, p, 0 if omit else INTERVAL + 1, 0.55, 0.16, key)]
            return returned

    trial = Pointer()
    trial.joint = joint
    marks = tuple(Glyph(7, 12, bytes([159, t, 180, 164]) * 84, suggested="X") for t in [0, 12, 129, 146])
    separator = replace(marks[0], method="layout")
    original = Folio((*marks[:2], separator, *marks[2:]))
    desk = N(agent=N(joint=joint), source_readers={"native": trial})
    return desk, Folio((marks[2],)), original, dict(layout={"positions": [0, 1, 3, 4]})


def test_browser_returns_source_and_receivable_code(original):
    desk, query, page, info = original
    answer = select(desk, "native", query, page, info, compare=True)
    json.dumps(answer, allow_nan=False)
    reply = answer["answer"]
    assert answer["estimated_answer"] == "AA"
    assert answer["original_positions"] == (1, 3)
    assert not answer["comparison"]["same"] and answer["comparison"]["positions"] == (0,)
    assert not answer["comparison"]["same_picture"]
    assert unpack(b64decode(reply["html"])).strip_labels() == page.take([1, 3]).strip_labels()
    received, pos = Page.prepare(page, [0, 1, 3, 4]).locate(b64decode(answer["edges"]))
    assert pos == (1, 3)
    assert received.strip_labels() == page.take([1, 3]).strip_labels()
    from radial.stream_quote_page import transport

    edge = b64decode(answer["edges"])
    as_json = json.loads(json.dumps(answer["selection"]))
    assert b64decode(reply["eqg"]) == transport(
        desk.agent.joint, Page.prepare(page, as_json["positions"]), edge, as_json
    )
    assert select(desk, "native", query, page, info)["comparison"] is None


def test_browser_requires_unchanged_layout_and_available_reader(original):
    desk, q, page, info = original
    for key, prompt, data in [
        ("native", None, info),
        ("missing", q, info),
        ([], q, info),
        ("native", q, dict(changed=[1])),
        ("native", q, dict(layout={"positions": [0, 3, 4]})),
    ]:
        with pytest.raises(ValueError):
            select(desk, key, prompt, page, data)
    with pytest.raises(ValueError):
        select(desk, "native", q, page, info, compare="False")
    with pytest.raises(ValueError):
        attach(N(partner=None), {}, [("partner", "")])
    with pytest.raises(ValueError):
        attach(N(), {}, [("unknown", "")])
