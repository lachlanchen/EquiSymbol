import json

import pytest

from test_shared_reader import loaded, page  # noqa: F401

from equisymbol import sightline_model as app
from equisymbol.visual_dialogue import ink
from research.shared_reader import use, run
from research.diagram_coupling import deck


def test_first_picture_only(monkeypatch):
    monkeypatch.setattr(run, "COUNT", 3)
    items = [dict(rgb=p, row=i) for i, p in enumerate("AABAACC")]
    assert run.select(items) == (0, 2, 5)
    with pytest.raises(ValueError):
        run.select(items[:5])


def test_scene(loaded, page):  # noqa: F811
    src = dict(rgb=ink.visual_hash(page.picture()), question="Which number?")
    with app.armed(loaded) as reader:
        for name in ("typed", "photograph"):
            x = use.photo(reader, src, page, name)
            result = json.loads(json.dumps(x))
            assert run.same(result, {**result, "elapsed": 0.0})
            row = {"rgb": x["source"], "printed": x["question"]}
            adr = ("trial", "photo", 4, name)
            earlier = dict(
                record=result["record"], marks=x["marks"], packet=x["answer"]
            )
            got = run.compare(
                dict(result, task="photo", row=4, method=name),
                "trial",
                {adr: earlier},
                {"photo": {4: row}},
            )
            assert all(got.values())


def test_plates(loaded, page):  # noqa: F811
    src = dict(
        rgb=ink.visual_hash(page.picture()),
        question="Which number?",
        options=["3", "4", "5", "6"],
    )
    from equisymbol.visual_dialogue.diagram_coupling import Choices

    c = Choices(src["question"], src["options"])
    with app.armed(loaded) as reader:
        for mode in ("printed", "typed", "conventional", "three", "crossed"):
            result = use.choice(reader, src, page, mode)
            assert use.sha(deck.pack(c.answer(result["index"]))) == result["plate"]
            if mode == "typed":
                assert not result["views"]
            if mode == "three":
                assert len(result["views"]) == 3
            assert result["answer"] != result["plate"]
