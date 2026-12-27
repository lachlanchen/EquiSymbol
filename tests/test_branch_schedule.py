"""Boundary case for the two fits' shared training order."""

from research.branch_reading import fit


def test_batch_size_and_memory_budget():
    roster = [{"widths": (100 + i % 292, 10, 25, 25, 25, 25)} for i in range(525)]
    plan = list(fit.batches(roster))
    again = list(fit.batches(roster))
    assert len(plan) == fit.PASSES * 66
    assert all(
        i == j and (z == w).all() for (i, z), (j, w) in zip(plan, again, strict=True)
    )
    assert sorted(int(i) for _, ids in plan for i in ids) == sorted(
        list(range(len(roster))) * 3
    )
    assert any(len(ids) < fit.SIZE for _, ids in plan)
    divided = 0
    for _, ids in plan:
        batch = [roster[j] for j in ids]
        parts = list(fit.split(batch))
        divided += len(parts) > 1
        assert sum(parts, []) == batch
        for g in parts:
            for mode in ("full", "shared"):
                x = fit.network.plan([v["widths"] for v in g], mode)
                assert x.work <= fit.LIMIT
    assert divided
