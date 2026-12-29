from copy import deepcopy
import json
from threading import RLock
from types import SimpleNamespace

import numpy as np
import pytest

from equisymbol.document_eye import conversation as room
from equisymbol.visual_dialogue import surface
from research.reading_conversation import study as t, score, check


@pytest.mark.parametrize("length,closed", [(0, True), (1, False), (4, True)])
def test_tape(length, closed):
    pen = surface.Surface()
    scores = np.zeros(surface.SIZE, np.float32)
    steps = [pen.index.joint.alphabet.encode("G")[0]] * length
    if closed:
        steps.append(151645)
    for value in steps:
        scores[value] = 1
        pen.step(scores)
        scores[value] = 0
    doc, files = room.display(pen.finish())
    record = json.loads(
        json.dumps(
            doc
            | dict(
                limit=len(steps) if not closed else 64,
                sha256={k: room.pages.sha(v) for k, v in files.items()},
            )
        )
    )
    assert room.replay(record, files) == len(steps)
    other = deepcopy(record)
    other["answer"]["feedback"][0] += 1
    with pytest.raises(ValueError):
        room.replay(other, files)
    with pytest.raises(ValueError):
        room.replay(record, {**files, "written.png": files["written.png"] + b"!"})


def test_forget():
    b = object.__new__(room.Conversation)
    b.net = SimpleNamespace(lock=RLock())
    b.notebook = SimpleNamespace(history=None, close=lambda: None)
    b.origin = {"before": True}
    b.turn = 1
    b.reset()
    assert not b.ready and b.origin is None and b.turn == 0
    with pytest.raises(ValueError, match="follow-up"):
        b.ask("It?", follow=True)


def test_later_pairing():
    grades = []
    for d, name in enumerate(t.data.DOMAINS):
        for i in range(t.PER):
            for m in t.BRANCHES:
                for j in range(4):
                    value = float(m == "intact" or (m == "single" and j == 0))
                    grades.append(
                        dict(
                            i=i + d * t.PER,
                            mode=m,
                            domain=name,
                            turn=j,
                            seconds=1.0,
                            sent=m != "single" or j > 0,
                            usable=True,
                            missing=False,
                            f1=value,
                            em=value,
                            decisions=5,
                            stop="stop",
                        )
                    )
    result = score.aggregate(grades)
    assert result["recommend"]
    assert result["paired"]["single"]["f1"]["ci"] == [1.0, 1.0]
    for row in grades:
        if row["domain"] == t.data.DOMAINS[0]:
            row.update(f1=0.0)
    assert not score.aggregate(grades)["recommend"]


def test_independent_weighting():
    assert check.recount(["oranges", "apple", "pear", "pears"], "The oranges!") == (
        0.75,
        0.75,
    )
    assert check.recount(["A cream pie", "cream pie"], "pie") == (0.0, 2 / 3)
    assert check.recount(["The"], "a") == (1, 1)
