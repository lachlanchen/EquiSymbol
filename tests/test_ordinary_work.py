"""Separate a correct numeral, a supported derivation and deployment parity."""

from hashlib import sha256
import numpy as np
import pytest

from equisymbol.calculation_paths.choice import choose
from research.ordinary_work import score, emit


def test_order_uses_only_public_digest():
    def digest(x):
        return sha256(str(x).encode()).hexdigest()

    rows = [
        dict(corpus="other" if i % 2 == 0 else "main", picture=digest(i))
        for i in range(100)
    ]
    assert (
        emit.order(rows, 12)
        == sorted(range(1, 100, 2), key=lambda i: digest("one-by-one/" + digest(i)))[
            :12
        ]
    )
    with pytest.raises(ValueError):
        emit.order(rows, 60)


def test_first_matching_decimal_and_stops():
    rows = [
        dict(text="8 | " + v, stop="eos")
        for v in ("8", "2.00", "4", "2", "4", "4", "2", "4", "1")
    ]
    rows[2]["stop"] = "limit"
    report = dict(paths=rows, **choose(rows))
    assert score.choice(report) == (rows[0], rows[1])
    with pytest.raises(ValueError):
        score.choice(dict(report, index=3))
    with pytest.raises(ValueError):
        score.choice(dict(report, paths=rows[:-1]))


def test_second_grader_and_packets():
    a, b, c = [
        dict(text=v, packet=i, stop="eos")
        for i, v in enumerate(("3+4=7 | 7", "2+2=5 | 5", "3+2=5 | 5"), 1)
    ]
    rows = [a, b, c] * 3
    extra = dict(paths=rows, **choose(rows))

    def call(r):
        return dict(
            components={"input": "q"}, sha256=r["packet"], text=r["text"], stop="eos"
        )

    pair = dict(work=dict(row=call(c)), paths=dict(row=call(b), extra=extra))
    before = [dict(r, output=r["packet"]) for r in rows]
    old = dict(paths=before, choice=choose(rows), ordinary=before[0], view="q")
    rec = score.grade_one(pair, old, "5")
    assert rec["same"] == rec["input_agree"] == 1 and rec["support"] == 6
    assert rec["current"]["vote"]["exact"] == rec["current"]["single"]["joint"] == 1
    assert rec["current"]["vote"]["joint"] == 0
    assert rec["agree"] == dict(single=0, initial=1, vote=1)
    assert not rec["ordinary_vote"] and not rec["ordinary_first"]


def test_paired_resampling_accounts_for_losses():
    def result(v):
        return dict(exact=v, joint=0)

    samples = np.array([[0, 0, 0], [1, 1, 1], [0, 1, 2]])
    m = score.paired(
        list(map(result, [0, 1, 1])), list(map(result, [1, 0, 0])), samples
    )
    assert m["exact"]["gains"] == 2 and m["exact"]["losses"] == 1
    assert m["exact"]["difference"] == pytest.approx(1 / 3)
    assert m["exact"]["lower"] < 0 < m["exact"]["upper"]
    assert m["joint"]["upper"] == m["joint"]["lower"] == 0
