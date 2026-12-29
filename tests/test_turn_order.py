import numpy as np
import pytest
from research.turn_memory.learning import schedules, MAX_VIEWS


def test_every_turn_trained_once_without_an_orphan():
    rng = np.random.default_rng(32)
    lengths = rng.integers(1, 37, 400)
    t = np.concatenate([np.arange(n) for n in lengths])
    context = rng.integers(1, 10, len(t))
    plans = []
    for epoch in range(3):
        seen = np.zeros(len(t), int)
        plan = list(schedules(t, context, epoch))
        assert any(k for _, k in plan)
        for ids, skip in plan:
            assert sum(context[ids]) <= MAX_VIEWS
            assert skip == bool(t[ids[skip]])
            for j in range(skip, len(ids)):
                i = ids[j]
                if t[i]:
                    assert j > 0 and ids[j - 1] == i - 1
                seen[i] += 1
        assert (seen == 1).all()
        plans.append(plan)
    assert plans[0] != plans[1] and plans[0] == list(schedules(t, context, 0))


@pytest.mark.parametrize(
    "turn,w",
    [
        ([0, 2], [1, 1]),
        ([3, 4], [1, 1]),
        ([0, 1], [17, 1]),
        ([0, 1], [4, 0]),
        ([0], [1, 1]),
    ],
)
def test_bad_chronology(turn, w):
    with pytest.raises(ValueError):
        list(schedules(np.array(turn), np.array(w), 0))
