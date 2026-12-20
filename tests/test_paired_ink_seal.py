import json
from types import SimpleNamespace as NS

import pytest
from equisymbol import paired_excerpts as p
from equisymbol.visual_dialogue import ink
from research.paired_ink import seal


def test_law_and_comparator():
    q = ink.typeset("Give me the picture and its caption.").strip_labels()
    rec = p.intent(p.model.Question(), q).record()
    assert seal.verify_plan(rec, len(q)) < 1e-6
    wrong = rec.copy()
    wrong["sites"] = list(reversed(rec["sites"]))
    wrong["order"] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    wrong["units"] = ("type", "drawing")
    with pytest.raises(AssertionError):
        seal.verify_plan(wrong, len(q))


def test_mixed_corruption():
    word = "金文"
    stroke = ink.letter("土")
    strip = ink.letter("X")
    printer = p.Print([None, word])
    leaf = NS(status="ready", items=[NS(original=stroke, strip=strip, reading=word)])
    plan = p.Instruction(1, ("drawing", "type"), {})
    reply = p.write(plan, leaf, None, printer)
    fields = json.loads(
        json.dumps(dict(plan=plan.record(), named=None, paired=reply.record()))
    )
    args = (fields, "paired", leaf, reply.packet.ink, printer.letters, printer.alpha)
    seal.check_reply(*args)
    fields["paired"]["runs"][1]["text"] = "张三"
    with pytest.raises(AssertionError):
        seal.check_reply(*args)
    fields["paired"]["runs"][1]["text"] = word
    fields["paired"]["runs"][0]["address"] = 1
    with pytest.raises(AssertionError):
        seal.check_reply(*args)


def test_rejection_vs_absence():
    assert seal.resolve(
        {"location": 0}, NS(status="ready", items=[1]), None, False
    ) == ("unresolved", [])
    assert seal.resolve(
        {"location": -1}, NS(status="no_plate", items=[]), None, False
    ) == ("no_plate", [])
