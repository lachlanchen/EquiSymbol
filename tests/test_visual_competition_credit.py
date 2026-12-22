import pytest

from research.visual_competition import study, result, recount


def synthetic(i):
    photo = "photo-" + str(i // 3)
    data = dict(ordinal=i, id=i, rgb=photo)
    upper = bool(i % 3)
    b = [8 * int(upper), 0, 8 + 8 * int(upper), 3]
    word = str(int(upper))
    correct = i % 5 != 0
    ticket = dict(**data, box=b, name=word, size=[16, 4])
    answer = dict(
        **data,
        views={
            "intact": {
                "record": dict(stop=("stop" if correct else "cap"), text=word),
                "packet": "test",
            }
        },
    )
    previous = dict(
        ordinal=i,
        image=photo,
        short=False,
        narrow=False,
        new=False,
        views={
            "intact": dict(
                exact=correct,
                arms={
                    k: dict(hit=True, iou=1.0, joint=correct)
                    for k in ("map", "combined")
                },
            )
        },
    )
    trials = {
        k: dict(index=1, order=[], scores=[], strict=True)
        for k in ("full", "grouped", "early")
    }
    ns = {
        k: 1000 + i * j
        for j, k in enumerate(
            ("full", "early", "grouped", "auxiliary", "read", "foreign")
        )
    }
    rec = dict(
        **data,
        packets=dict(intact="test"),
        cases=i % 3,
        exchanged_cases=1,
        empty=False,
        choices={
            k: int(k in ("map", "combined") or i % 4 == j % 4)
            for j, k in enumerate(study.CHOICES)
        },
        outputs={"0": dict(box=[2, 0, 14, 1]), "1": dict(box=b)},
        trials=trials,
        ns=ns,
        readings=[dict(end=True)] * 96,
    )
    return rec, ticket, answer, previous


def test_oracle_join_and_time():
    x = [synthetic(i) for i in range(51)]
    records, refs, answers, previous = zip(*x)
    rows = [result.grade(*r) for r in x]
    assert rows[0]["outcomes"]["map"] == {"iou": 1.0, "hit": True, "joint": False}
    actual = recount.rectangles(answers, refs, previous, records, rows)
    assert actual["photos"] == 17 and actual["arms"]["map"]["hit"] == 17
    assert actual["arms"]["map"]["exchanged"] == 0 and actual["both_exact"] == 10
    ci = result.paired(rows, draws=513)
    assert recount.intervals([r["rgb"] for r in refs], rows, ci, repeats=513) < 1e-14
    cost = dict(usage=result.usage(records), ns=result.latency(records))
    recount.costs(rows, cost, records)
    assert result.decisions(
        dict(
            counts=dict(
                early_vs_grouped_winner=0,
                early_vs_grouped_scores=0,
                early_vs_full_winner=0,
            )
        ),
        ci,
    ) == recount.gates(records, ci)
    ci["full/early/ms"]["high"] += 0.5
    with pytest.raises(AssertionError):
        recount.intervals([r["rgb"] for r in refs], rows, ci, repeats=513)


def test_grouping_protects_photographs():
    # Four questions on a single photograph constitute only one draw.
    rows = [result.grade(*synthetic(i)) for i in range(4)]
    for r in rows:
        r["image"] = "same"
    for value in result.paired(rows, draws=100).values():
        assert (
            abs(value["high"] - value["delta"]) < 1e-13
            and abs(value["low"] - value["high"]) < 1e-13
        )
