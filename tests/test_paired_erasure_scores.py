from itertools import product
import numpy as np
import pytest

from research.paired_erasure import grade as g
from research.paired_erasure import study as s


def reply(text, q="date", v="a", stop="stop"):
    return dict(
        question=q,
        visual=v,
        id=q,
        packet=text,
        marks=text,
        record=dict(
            valid=stop == "stop",
            stop=stop,
            text=text,
            visible=text,
            feedback=[3],
            boundaries=[[stop, 1, 1]],
        ),
    )


def test_crossing_with_a_capped_and_identical_prediction():
    first = [reply("MON"), reply("3.12", "total", stop="cap")]
    cells = []
    views = []
    for a in s.ARMS:
        for q in s.KEYS:
            picked = a + q
            views.append(
                dict(
                    arm=a, owner=q, visual=picked, indices=[len(cells), len(cells) + 1]
                )
            )
            for key in s.KEYS:
                value = (
                    "X"
                    if key == q and a == "across"
                    else ("MON" if key == "date" else "3.12")
                )
                cells.append(reply(value, key, picked))
    record = dict(calls=cells, views=views)
    r = g.cross(first, record, dict(date="mon", total="3.12"))
    assert (r["across"]["visible"], r["across"]["correct"]) == ("0100", "0110")
    assert (r["address"]["visible"], r["address"]["correct"]) == ("1100", "1111")
    assert g.trials(first[1], reply("3.12", stop="cap"), "3.12")["visible"] is False
    cells[2]["visual"] = "wrong"
    with pytest.raises(ValueError):
        g.cross(first, record, {})


def test_binary_extrema_and_perfect_cancellation():
    a = np.array(list(product([0, 1], repeat=4)))
    rec, t = g.summarize(a)
    assert (rec["both_positive"], rec["both_negative"], rec["value"]) == (1, 1, 0)
    assert (a[t == 2] == [0, 1, 1, 0]).all()
    assert (a[t == -2] == [1, 0, 0, 1]).all()
    assert np.all(t[(a[:, ::2] == a[:, 1::2]).all(axis=1)] == 0)


def trial(a, b):
    return {
        name: dict.fromkeys(g.PRIMARY + g.OTHER, data)
        for name, data in zip(s.ARMS, (a, b), strict=True)
    }


def test_intervals_pair_by_page():
    assert g.matrix([])["pages"] == 0
    rows = [trial("0110", "1111") for _ in range(12)]
    r = g.matrix(rows)
    assert g.decision(r) == dict(specific=True, added=True)
    assert r["correct"]["difference"]["ci"] == [1, 1]
    mixed = [trial("0110", "0110"), trial("0100", "0100")] * 3
    v = g.matrix(mixed)
    assert v == g.matrix(mixed[::-1])
    assert v["correct"]["difference"]["ci"] == [0, 0]
    assert g.decision(v) == dict(specific=True, added=False)
    v["visible"]["across"]["ci"][0] = 0
    assert g.decision(v) == dict(specific=False, added=False)


def test_visual_success_keeps_whitespace_and_currency():
    trial = g.trials(reply("RM 1.00"), reply("RM 1.00"), "1.00")
    assert trial["visible"] and not trial["correct"]
    assert not g.trials(reply("7"), reply(" 7 "), "7")["visible"]
    assert g.trials(reply("7"), reply(" 7 "), "7")["correct"]
