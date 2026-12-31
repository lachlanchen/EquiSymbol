"""The saved first answer must be the start of the next question, including unnamed ink."""

import json

import pytest

from equisymbol.day import across, across_run as run


class Seen:
    def __init__(self, *answers):
        self.answers = iter(answers)

    def respond(self, page, request, out, cancel):
        out.add("page", across.marks(page))
        out.add("question", across.marks(request))
        x = next(self.answers)
        row = dict(action="declined", changed=[], locations=[], used_previous=False)
        if x is not None:
            out.add("answer", across.marks(x))
            if x == "0":
                row.update(action="literal")
            else:
                row.update(
                    action="quote", locations=[dict(kind="quote", start=0, stop=len(x))]
                )
        return row


def record(*responses, question="Where?"):
    return across.read_both(
        Seen(*responses),
        (
            ("text", "Ada lived here."),
            ("text", question),
            ("text", "Kenmare in Kerry."),
            {},
            {},
        ),
    )


def test_save_both(tmp_path):
    pair = run.Pair.receive(record("Ada", "Kenmare"))
    assert pair.answer.text == "Kenmare"
    assert pair.second.strips["question"].text == "Ada Where?"
    folder = pair.save(tmp_path / "both")
    manifest = json.loads((folder / "handoff.json").read_bytes())
    assert manifest["handoff"] == pair.handoff
    for k, files in manifest["files"].items():
        assert "answer.eqg" in files and "answer-14.png" in files
        assert all(
            run.glyphs.digest((folder / k / f).read_bytes()) == h
            for f, h in files.items()
        )
    assert manifest["files"]["second"]["question.eqg"] == pair.handoff["submitted"]
    assert (folder / "first" / "answer.eqg").read_bytes() == pair.first.answer.eqg
    with pytest.raises(FileExistsError):
        pair.save(folder)


@pytest.mark.parametrize("replies", [(None,), ("Ada", None)])
def test_refusal(replies):
    obj = run.Pair.receive(record(*replies))
    assert obj.answer is None
    assert (obj.second is None) == (len(replies) == 1)


def test_size_or_no_evidence():
    pair = run.Pair.receive(record("Ada", question="." * 253))
    assert pair.handoff["status"] == "full" and pair.answer is None
    assert run.Pair.receive(record("Ada", "0")).answer.text == "0"


def test_wrong_link_or_page_or_picture():
    x = record("Ada", "Kenmare")
    x["handoff"]["stop"] += 1
    with pytest.raises(ArithmeticError):
        run.Pair.receive(x)
    x = record("Ada", "Kerry")
    with pytest.raises(ArithmeticError):
        run.Pair.receive(x)
    x = record("Ada", "Kenmare")
    x["paragraphs"]["8"] = x["strips"]["answer"]["png"]
    with pytest.raises((ArithmeticError, ValueError)):
        run.Pair.receive(x)
