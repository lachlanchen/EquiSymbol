"""Check ink handoff without weights. A stand-in records the received pixels."""

import subprocess
import pytest

from equisymbol.day import across as a


def typed(value):
    return {"kind": "text", "data": value}


def row(question="Whose city?"):
    return dict(
        mode="lens",
        reader=a.KEY,
        page=typed("A"),
        second=typed("B"),
        question=typed(question),
        previous=None,
    )


class Record:
    def __init__(self, answers):
        self.asked = []
        self.answers = iter(answers)

    def respond(self, page, question, out, cancel):
        self.asked.append((page, question))
        out.add("question", a.marks(question))
        out.add("page", a.marks(page))
        x = next(self.answers)
        if x is not None:
            out.add("answer", a.marks(x))
        return {"action": "declined" if x is None else "quote"}


def test_real_glyph_join():
    visitor = Record(["Agnes", "Cork"])
    d = a.read_both(visitor, a.inputs(row()))
    assert visitor.asked == [("A", "Whose city?"), ("B", a.field(d, "question"))]
    assert a.marks(a.field(d, "question")) == a.marks("Agnes Whose city?")
    assert a.marks(a.field(d, "answer")) == a.marks("Cork")
    assert d["handoff"]["stop"] == 5
    assert d["handoff"]["strip"] == d["earlier"]["strips"]["answer"]["packet"]
    assert d["handoff"]["question"] == d["earlier"]["strips"]["question"]["packet"]
    assert d["handoff"]["submitted"] == d["strips"]["question"]["packet"]
    assert all(x["paragraphs"] for x in [d["earlier"], d])


@pytest.mark.parametrize("ans,state", [(None, "declined"), ("Agnes", "full")])
def test_incomplete(ans, state):
    v = Record([ans])
    d = a.read_both(v, a.inputs(row("a" * 251)))
    assert d["handoff"] == dict(status=state, steps=1) and len(v.asked) == 1
    assert "earlier" not in d


def test_reject_extra_instructions():
    for z in [dict(previous=typed("B")), dict(answer="Roma"), dict(second=None)]:
        with pytest.raises(a.BadInput):
            a.inputs({**row(), **z})


def test_browser_bundle():
    js = a.assets(a.paragraphs.typeset(a.questions.assets()[0]))
    assert js.count("pad(other.id, 4096)") == 1
    subprocess.run(["node", "--check", "-"], input=js.encode(), check=True)
    first = a.Desk().about()["lens"]
    assert first["default"] == a.KEY
    assert first["readers"][a.KEY]["pin"] == a.PIN and "unified" in first["readers"]
