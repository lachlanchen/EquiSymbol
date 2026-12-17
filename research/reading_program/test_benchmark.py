"""Exercise the timing unit, byte comparison and stopping rules without data."""

from io import BytesIO
from zipfile import ZipFile
import pytest
from . import benchmark as bench


def trial(flow=112, program=100):
    return [
        dict(
            index=i,
            view=v,
            reply=True,
            repeatable=True,
            same={"crop": True, "field": True},
            drift={"match": 0},
            score=0,
            times=[dict(flow=flow, program=program) for _ in range(5)],
        )
        for i in range(32)
        for v in ("daylight", "dim")
    ]


def test_require_two_views_and_every_output():
    test = bench.summarize_trial
    good = trial()
    assert test(good)["admitted"]
    assert test(trial(100, 90))["admitted"]
    assert not test(trial(111, 100))["admitted"]
    for change in [
        dict(score=2.0**-30),
        dict(reply=False),
        dict(repeatable=False),
        dict(same={"crop": False, "field": True}),
    ]:
        rows = trial()
        rows[35].update(change)
        assert not test(rows)["admitted"]
    assert not test(good[::2])["admitted"]
    good[-1] = good[1]
    with pytest.raises(AssertionError):
        test(good)


def observations():
    return [
        dict(
            format=v,
            key=k,
            ordinal=i,
            slot=s,
            sweep=j,
            flow=2 * (i + s + j + 1),
            program=i + s + j + 1,
            equal=True,
        )
        for v in bench.r.VIEWS
        for k in bench.r.NAMES
        for i in range(16)
        for s in (0, 1)
        for j in range(3)
    ]


def test_article_and_all_repetitions_travel_together():
    rows = observations()
    for group in bench.paired(rows, 250).values():
        assert group["ratio_total"] == 2 and group["interval"] == [2.0, 2.0]
        assert group["unchanged"] == 384 and len(group["program"]["passes"]) == 3
    # Large within-question variation cancels within its paired unit.
    for row in rows:
        row["flow"] += 1 if row["slot"] == 0 else -1
    for group in bench.paired(rows, 250).values():
        assert group["interval"] == [2.0, 2.0]
    rows[0] = rows[1]
    with pytest.raises(AssertionError):
        bench.paired(rows, 4)


def test_no_missing_or_repainted_pixels():
    with ZipFile(BytesIO(), "w") as z:
        z.writestr("crop", b"abc")
        check = bench.Bytes(z)
        check.writestr("crop", b"abc")
        assert check.missing == 0
        check.writestr("crop", b"abcd")
        check.writestr("absent", b"abc")
        assert check.missing == 2
