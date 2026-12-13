import torch
from radial.stream_brush import Brush, Reader
from research.emit_stream_brush import intervention
from research.grade_stream_brush import next_other, report
from research.select_stream_brush import from_state
import pytest


def test_distinct_exchange():
    assert next_other([1, 1, 2, 1]) == [2, 2, 3, 2]
    with pytest.raises(ValueError):
        next_other([1, 1])


def test_hits_and_refusals():
    truth = []
    values = []
    for i, c in enumerate("abc"):
        truth.append(dict(c=c, hand=str(i), shape=c, kind="篆书", clean=True, grade="clear"))
        q = [c, "z", "y", "x", "v"]
        pre = dict(
            text="a", strict="a", diagnostic=q, original=True, visual={"retained": True}, category="seal"
        )
        h = dict(text=c if i else None, guesses=q, group=False, confidence=0.8)
        values.append(dict(prior=pre, direct=q, nested={str(w): q for w in [32, 64, 128]}, reading=h))
    _, d = report(truth, values, 3, {"b"}, {"a", "b", "c"})
    assert d["complete"]["right"]["selected"] == 3
    assert d["complete"]["right"]["old"] == 3 and d["primary"]["listed"] == 3
    assert d["complete"]["right"]["camera"] == 1
    assert d["primary"]["right"]["declared"] == 2 and d["primary"]["issued"] == 2
    assert d["primary"]["right"]["moved"] == 0
    assert d["contrasts"]["hand"]["moved"]["interval"] == [1, 1]
    assert d["contrasts"]["c"]["direct"]["interval"] == [0, 0]
    assert from_state("nested128") == ("nested", 128)


def test_score_intervention():
    r = Reader(Brush(512, 32).eval(), [chr(2000 + i) for i in range(512)], 0.9)
    _, field = r.grid.scores(torch.ones(1, 32))
    assert intervention(r, field[0], r.letters[0]) == dict(recovered=7, rejected=8, changed=True)
