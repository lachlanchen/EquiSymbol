from research.parallel_reading import project as p
import pytest


def quartet(n):
    return [
        dict(
            row=i,
            group=i // 4,
            view=p.s.VIEWS[i % 2],
            form=p.s.OPTIONS[(i // 2) % 2],
            student={"ids": [0] * (20 + i % 4)},
            teacher={"ids": [0] * 20},
            y=[3, 5, 9] if i % 4 < 2 else [3, 6, 8, 9],
            branch=1,
        )
        for i in range(4 * n)
    ]


def test_groups_stay_whole():
    data = quartet(24)
    bins = p.plan(data, limit=256, targets=200)
    assert len(bins) == 6 and bins == p.plan(data, limit=256, targets=200)
    for step in bins:
        assert len(step) == 2
        for micro in step:
            assert len(micro) == 8
            for j in [0, 4]:
                assert len({data[i]["group"] for i in micro[j : j + 4]}) == 1


def test_wrong_position_and_oversized_group_fail():
    rows = quartet(4)
    with pytest.raises(ValueError):
        p.plan(rows, limit=64)
    with pytest.raises(ValueError):
        p.plan(rows, targets=12)
    rows[3]["branch"] = 2
    with pytest.raises(AssertionError):
        p.plan(rows)
