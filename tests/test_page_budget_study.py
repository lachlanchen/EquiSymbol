"""Fixture with real compositor, physical coding, decision boundaries and priors."""


import numpy as np
import pytest

from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import surface, reading_edition
from radial.ilm.tokens import lexicon
from research.page_budget import seal, study, recount, grade
from research.visual_dialogue import common as c


def test_plan():
    for p, h in [
        (study.A / "protocol.md", study.PLAN),
        (study.A / "theory.md", study.THEORY),
        (study.L, study.PACK),
        (study.path("proof"), study.PROOF),
    ]:
        c.check(p, h)
    assert len(study.ARMS) == 5
    for i in range(5):
        assert set(study.order(i)) == set(study.ARMS)
        assert study.order(i)[0] == study.ARMS[i]


@pytest.mark.parametrize(
    "s,val",
    [
        ("0.7 %", "0.7"),
        (" 1,302 ", "1302"),
        ("3,1", None),
        ("订正 14", None),
        ("７７", "77"),
        ("41% %", None),
        ("3.00", "3.00"),
        ("5.", None),
        ("1..000", None),
        ("1,123,456", "1123456"),
        ("2 M", None),
    ],
)
def test_literal_reading(s, val):
    assert grade.clean(s) == recount.number(s) == val


def test_count_first_at_pixels(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "OUTPUT", tmp_path)
    where = tmp_path / "0" / "a"
    where.mkdir(parents=True)
    pen = surface.Surface()
    code = pen.index.joint.alphabet.words.index(b"7")
    for i in (code, code, pen.index.stops[-1]):
        v = np.full(surface.SIZE, -1, np.float32)
        v[i] = 100
        pen.step(v)
    q = pen.finish()
    assert q.complete and q.text == "77"
    files = {
        "decisions.eqg": Carrier.make(lexicon(), q.raw).payload,
        "answer.eqg": q.displayed.payload,
        "answer.png": reading_edition.printed(q.displayed)[0],
    }
    for k, a in files.items():
        (where / k).write_bytes(a)
    row = dict(
        id=0,
        arm="a",
        answer=q.record(),
        complete=True,
        stop=q.stop,
        files={k: c.digest(v) for k, v in files.items()},
        page=3,
        item=0,
        variant=0,
    )
    assert seal.replay(row, where) == 3
    assert grade.read(row) == ("77", "77")
    assert recount.mark({3: ["77", "76"]}, row) == 1
    assert recount.mark({3: ["77", "76"]}, dict(row, variant=1)) == 0
    row["answer"]["feedback"] = [code + 1, code, pen.index.stops[-1]]
    with pytest.raises(AssertionError):
        seal.replay(row, where)


def test_paired_draws():
    a = np.array([0.0, 1.0, 0.25, 0.75])
    out = grade.compare(a, dict(first=a.copy(), second=a * 0))
    assert out["first"]["ci"] == [0, 0]
    assert out["second"]["pages_won"] == 3
