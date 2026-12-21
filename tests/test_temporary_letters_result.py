import copy
import pytest
from research.temporary_letters import result as r, recount


def row(i, g, v):
    d = dict(
        group=g,
        full=True,
        ceiling=True,
        plain=1,
        prior={"predict": i % 2 == 0, "transfer": i % 3 == 0},
    )
    record = dict(stable=True, stats={}, residuals=[0.25], results={})
    for arm in (*r.ARMS, "opposite"):
        good = arm != "opposite" and (arm != "single" or i > 0) and v
        record["results"][arm] = dict(
            whole=good,
            cells=4 * int(good),
            other=4 * int(not good),
            missing=0,
            swapped=0,
            distractor=0,
        )
    return dict(d, **{k: record for k in r.TYPES})


def test_boot():
    rows = [row(i, str(i // 3), i % 5 != 3) for i in range(23)]
    a = {channel: r.stats(rows, channel) for channel in r.TYPES}
    assert a["typed"]["cycle_minus"]["single"]["gain"] == 1
    assert a["typed"]["complete"]["cycle"] == 19
    assert recount.check_panel(rows, a) == 10
    broken = copy.deepcopy(a)
    broken["picture"]["cycle_minus"]["opposite"]["low"] += 1e-5
    with pytest.raises(AssertionError):
        recount.check_panel(rows, broken)


def test_cross():
    def z(i):
        return dict(
            return_by_arm=dict(
                cycle=dict(winner=i, stop="complete", opaque=True, ties=[i])
            )
        )

    data = dict(
        images={
            k: dict(queries={"typed0": z(i), "typed1": z(1 - i)})
            for i, k in enumerate(r.EDIT)
        }
    )
    before = dict(hits={"first": [0, 1], "second": [1, 0]}, available=True)
    opposite = r.outcomes(data, before, "typed", "opposite")
    assert not opposite["whole"] and opposite["swapped"] == 4
    real = r.outcomes(data, before, "typed", "cycle")
    assert real["whole"] and real["cells"] == 4 and real["opaque"] == 4
    before["available"] = False
    with pytest.raises(ValueError):
        r.outcomes(data, before, "typed", "cycle")
