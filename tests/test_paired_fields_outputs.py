from research.paired_fields import generate as g
import pytest


def test_batch_calls():
    data = [
        dict(
            key=str(i),
            view=i % 8,
            row=i,
            topic="form",
            lang="zh",
            student=dict(ids=[0] * n),
        )
        for i, n in enumerate(
            [190, 1500, 800, 12, 199, 200, 1600, 1500, 1199, 1198, 600] * 4
        )
    ]
    seen = []
    for j, pack in enumerate(g.batches(data)):
        assert (
            len(pack) <= 16
            and len(pack) * max(len(row["student"]["ids"]) for row in pack) <= 4096
        )
        for row in pack:
            s = g.identity(row, j)
            assert s["key"] == str(s["row"]) and s["limit"] == 96 and s["batch"] == j
            seen.append(s["row"])
    assert sorted(seen) == list(range(len(data)))
    bad = dict(data[1], student=dict(ids=[0] * 3073))
    with pytest.raises(ValueError):
        list(g.batches([bad]))
