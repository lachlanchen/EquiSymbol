from types import SimpleNamespace as Obj
import numpy as np
import pytest
from equisymbol.ink_overlap import conditional, select
from equisymbol.window_reader import windows
from research.review_reading.calibrate import cutoff
from research.review_reading.inference import Recount
from research.review_reading.study import norm, cal


def obs(x, v):
    return dict(odds=x, failure=None, choices=dict(best=dict(text=v)))


def test_threshold_accounts_for_failure_and_tied_scores():
    records = [
        (obs(1, "pink"), ["pink"]),
        (obs(0, "red"), ["red"]),
        (obs(0, "red"), []),
        (obs(-1, "white"), []),
        (dict(failure="input"), ["red"]),
        (dict(failure="input"), []),
    ]
    r = cutoff(records)
    assert (
        r["threshold"] == 0.0
        and r["numerator"] == 1
        and r["denominator"] == 2
        and r["declines"] == 2
    )
    assert r["positive"] == 3 and r["negative"] == 3


def test_groups():
    assert norm("FIsh\u3000&\tchips ") == norm("fish & CHIPS")
    assert cal("photos", "HoteL \tOne ") == cal("photos", "HOTEL ONE")


@pytest.mark.parametrize("n", [1, 10, 95, 96, 98, 1234, 4096])
def test_crosscheck_whole_pages(n):
    rng = np.random.default_rng(264)
    q = 150
    plan = windows(n, q)
    bank = []
    for w in plan:
        values = np.full((w.size + q, 96), -np.inf, dtype="f4")
        for i in range(w.first, w.stop):
            size = min(96, n - i)
            values[i + q - w.origin, :size] = rng.normal(5, 10, size=size)
        bank.append((rng.normal(2, 3), values.flatten()))
    law, total = conditional(plan, q, bank, 96)
    best, overlap = select(law)

    def hit(x):
        return Obj(left=x.start, right=x.stop)

    candidate = Obj(
        step=Obj(question=q, observation=Obj(windows=plan)),
        best=hit(best),
        overlap=hit(overlap),
        peak=best.mass,
        best_value=best.utility,
        overlap_value=overlap.utility,
        odds=total,
    )
    audit = Recount()
    audit.check("synthetic", candidate, law, bank)
    assert audit.diff < 1e-10 and audit.drift < 1e-10 and audit.whole["synthetic"] == 1
    candidate.best_value += 0.1
    with pytest.raises(AssertionError):
        audit.check("synthetic", candidate, law, bank)
