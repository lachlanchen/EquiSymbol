from copy import deepcopy
import pytest
from research.answer_address.modalities import by_question, READERS


def data():
    for n in range(4):
        for v, i in [("typed", n // 2), ("pictured", n % 2)]:
            yield dict(
                view=v,
                corpus="drop",
                id=n,
                positive=True,
                kind="quantity",
                novel=n % 2 == 1,
                exposed=dict(page=n == 1, question=n == 3),
                group=n // 2,
                **{k: dict(em=i) for k in READERS},
            )


def test_both_views():
    pairs, clean = by_question(data())
    for k in READERS:
        assert pairs["all"][k] == dict(
            n=4, groups=2, both=1, type=1, image=1, neither=1
        )
        assert pairs["number"][k]["n"] == 2
        assert clean["drop"]["hits"][k] == 0 and clean["typed"]["hits"][k] == 1
        assert pairs["no_string"][k]["type"] == 1


def test_wrong_or_repeated():
    rows = list(data())
    with pytest.raises(AssertionError):
        by_question(rows + [deepcopy(rows[1])])
    rows[0]["group"] = -1
    with pytest.raises(AssertionError):
        by_question(rows)
