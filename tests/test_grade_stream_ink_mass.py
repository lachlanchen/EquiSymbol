from itertools import product
import pytest
from research.grade_stream_ink_mass import count, flags
from radial.stream_ink_mass import allowed, METHODS
from radial.stream_run_camera import Plan


def test_pairs():
    for n in range(1, 5):
        for areas in product(range(1, 6), repeat=n):
            labels = [i for i, x in enumerate(areas) for _ in range(x)]
            assert count(areas, 100) == (
                2 * sum(x == y for x in labels for y in labels) >= len(labels) ** 2
            )
    assert not count([], 800)
    with pytest.raises(AssertionError):
        count([10], 19)


@pytest.mark.parametrize("size", [(200, 100), (80, 100), (151, 100), (141, 100), (300, 100)])
def test_recount(size):
    t = 0.75
    for conf, cells in product(
        (0.52, 0.75, 0.761, 0.875, 0.9, 0.9375, 1.0),
        (
            (4, 4, []),
            (None, None, []),
            (32, 10, [1, 1]),
            (48, 30, [2, 2, 2]),
            (45, 18, [4, 1]),
            (29, None, []),
        ),
    ):
        p = Plan(0, 2, conf, (size[0] // 2,))
        shapes = [cells, (18, 12, [])]
        truth = {k: allowed(p, size, shapes, 19, t, k) for k in METHODS}
        row = dict(
            checks=truth,
            regions=shapes,
            boxes=p.boxes(size),
            proposal=2,
            axis=0,
            size=size,
            whole=False,
            confidence=conf,
        )
        assert flags(row, t) == truth
        bad = dict(truth, mass=not truth["mass"])
        with pytest.raises(AssertionError):
            flags(dict(row, checks=bad), t)
