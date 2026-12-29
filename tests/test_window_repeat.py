from collections import Counter

import pytest

from research.reading_windows.seal import verify_repeat


def test_same_outcomes_with_a_rounded_logsumexp():
    y = dict(
        rows=[[101, -0.75, 0.5, -1, 1]],
        probability=0.25,
        rank=-0.25,
        elapsed=2,
        released=False,
        original="first",
        failure=None,
    )
    z = dict(
        y,
        rows=[[101, -0.75 - 2**-20, 0.5, -1, 1]],
        rank=-0.25 - 2**-20,
        probability=0.25 - 2**-22,
        elapsed=3,
    )
    report = Counter()
    verify_repeat(y, z, report)
    assert report == dict(matches=1, rounded_views=1, max_logp_difference=2**-20)
    for key, change in (
        ("released", True),
        ("original", "changed"),
        ("rank", -0.3),
        ("rows", [[102, -0.75, 0.5, -1, 1]]),
        ("rows", []),
        ("rows", [[101, -0.75 - 2**-19, 0.5, -1, 1]]),
    ):
        with pytest.raises((AssertionError, ValueError)):
            verify_repeat(y, dict(z, **{key: change}), Counter())


@pytest.mark.parametrize("n", [1, 190, 191, 192, 704])
def test_one_view_does_not_need_a_stride(n):
    from research.reading_windows.seal import accepted

    r = accepted(n, 256, [[256 * 96, -1, 0, 0, 0]], "local", [0, 0])
    assert r["best"] == 0 and r["left"] == 0 and r["right"] == 1
    assert r["probability_empty"] == 0.5
