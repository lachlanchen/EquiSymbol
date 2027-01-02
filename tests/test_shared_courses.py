from itertools import product
import pytest
from research.shared_courses.interleave import schedule, certify


def test_ties_and_reordered_batches():
    sizes = [3, 1, 3]
    plan = schedule(sizes)
    assert plan == [(0, 0), (2, 0), (0, 1), (1, 0), (2, 1), (0, 2), (2, 2)]
    for i in range(len(plan) - 1):
        with pytest.raises(ValueError):
            certify(sizes, plan[:i] + [plan[i + 1], plan[i]] + plan[i + 2 :])
    with pytest.raises(ValueError):
        certify(sizes, plan[:-1])
    for bad in [[], [0], [True], [-1, 3], [1.5]]:
        with pytest.raises(ValueError):
            schedule(bad)


def test_check_all_prefixes_and_fair_bound():
    for counts in [
        *product(range(1, 7), repeat=4),
        (1,),
        (1, 1),
        (1, 1, 1, 101),
        (7274, 937, 1674, 1674),
    ]:
        plan = schedule(counts)
        result = certify(counts, plan)
        assert result["steps"] == sum(counts)
        assert max(result["peak_batches"]) <= 1.5
        if len(counts) == 4 and len(set(counts)) == 1:
            assert result["peak_batches"] == [0.75, 0.5, 0.5, 0.75]


def test_page_file_carries_the_camera_binding():
    from research.shared_courses import emit

    run = emit.c.read(emit.a.s.path("camera"), emit.CAMERA)
    assert run["verified"] and run["stage"] == "camera"
    browser = str(emit.a.s.camera.path("browser"))
    assert run["bindings"][browser] == emit.a.s.IDENTITY["camera"]
