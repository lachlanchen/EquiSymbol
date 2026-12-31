"""Inputs and outputs must survive the live glyph transport before scoring."""

from types import SimpleNamespace
import pymupdf as fitz
import pytest
from equisymbol import page_arithmetic as a, visible_pdf as v


def test_formula_output_and_direct_control():
    assert a.outcome("44/2|thousand", "eos", {})["result"]["rational"] == "22"
    assert a.outcome("44/2|thousand", "eos", {}, number=True)["status"] == "malformed"
    assert a.outcome("22|thousand", "limit", {})["status"] == "unfinished"
    for content in (None, "", "This is 22", "unknown|none"):
        assert a.outcome(content, "eos", {})["status"] == "malformed"
    with pytest.raises(ValueError):
        a.instructions("what?", "<|image_pad|>")
    assert a.instructions("what?", None) == a.instructions("what?", "")
    assert a.instructions("what?", "raw").endswith("\nQuestion: what?")


def test_picture_and_reading_survive():
    from equisymbol import reading_switch as sw
    from radial.ilm.tokens import lexicon
    from equisymbol.visible_reply import Carrier

    with fitz.open() as f:
        p = f.new_page(width=295, height=121)
        p.insert_text((15, 30), "Value", fontsize=18)
        p.insert_text((184, 30), "25,580", fontsize=18)
        p.insert_text((15, 84), "Cost", fontsize=18)
        p.insert_text((184, 84), "175", fontsize=18)
        source = f.tobytes()
    page = v.read(source)
    raw = Carrier.make(lexicon(), page.stream())
    received = Carrier.receive(lexicon(), raw.payload)
    assert received.ink == page.stream().strip_labels() and len(page.marks) == 18
    draft = a.layer(page)
    assert sw.spelling(draft.packet) == page.text
    assert draft.masked == 0
    question = a.question_packet("What share goes to costs?")
    assert a.question_packet(question.payload).ink == question.ink
    assert a.invoke(None, question, None, None).stop == "no_reading"
    res = a.outcome("100*175/25580 | percent", "eos", page.digits())["result"]
    assert [o["count"] for o in res["operands"]] == [0, 1, 1]
    assert not res["traced"] and res["rounded"] == "0.68"
    safe = a.layer(SimpleNamespace(text="get <|image_pad|> 99"))
    assert "<|" not in sw.spelling(safe.packet)
    assert a.layer(SimpleNamespace(text="")).packet is None


def test_balanced_order_and_independent_recount():
    from research.visible_page import check, grade, emit
    from research.visible_page.study import ARM

    assert all(
        sorted(emit.schedule(i)[j] for i in range(5)) == sorted(ARM) for j in range(5)
    )
    answers = [
        "(-1,250.25 + 2,500.50)*100/1,250.25|percent",
        "2 * 100 / ( 2 ) |percent",
        "100.011|percent",
        "100|none",
        "100|percent",
        "99.99|percent",
        "x",
        "100|none",
    ]
    q = {"answer": "100", "scale": "percent"}
    group = []
    for i in range(137):
        readings = {}
        for k, key in enumerate(ARM):
            text = answers[(i * 5 + k) % len(answers)]
            status = "limit" if i % 9 == 1 else "eos"
            response = dict(
                calculation=a.outcome(text, status, {}, number=key == "number"),
                wall_ns=105 + i,
                response=dict(
                    text=text, stop=status, ids=[1, 2], details={"input_pieces": 24}
                ),
            )
            report = grade.score(q, response)
            assert report == check.decision(q, response, key, {})
            readings[key] = report
        group.append(
            dict(source=str(i // 8), scale="percent", readings=readings, valid=True)
        )
    benchmark = grade.compare(group)
    check.audit(group, benchmark)
    benchmark["comparisons"]["both_number"]["ci"][0] += 0.004
    with pytest.raises(AssertionError):
        check.audit(group, benchmark)
