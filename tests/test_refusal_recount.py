import pytest
from research.paired_refusal import recount, stories


def test_raw_missing_and_abstained():
    for original, control, expected in [
        (("answer", "The Rook"), ("decline", None), 1),
        (("answer", "The Rook"), None, 0),
        (("decline", None), ("decline", None), 0),
        (None, ("decline", None), 0),
        (("answer", None), ("decline", None), 0),
    ]:
        mixed = recount.ballot(original, control, ["rook"])
        assert mixed["both"] == expected
        assert mixed["refusal"] == (control is not None)
        assert mixed["failure"] == (control is None or original is None)


def test_interval_by_multiplicities():
    data = []
    for i in range(53):
        for q in range(i % 4):
            for mode in ("typed", "pictured"):
                row = dict(
                    mode=mode, supported="first" if i % 3 else "second", movie=str(i)
                )
                for arm, cap in (("page", 3), ("paired", 2)):
                    row[arm] = recount.ballot(
                        ("answer", "blue") if q < cap else ("decline", None),
                        ("decline", None) if i % cap else ("answer", "red"),
                        ["Blue"],
                    )
                data.append(row)
    tab = stories.report(data, seed=20, trials=731)
    assert recount.verify(data, tab, 20, 731)[0] == 36
    tab["typed_first"]["totals"]["page"]["answer"] += 1
    with pytest.raises(AssertionError):
        recount.verify(data, tab, 20, 731)
