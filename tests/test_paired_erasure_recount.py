from copy import deepcopy
import numpy as np
import pytest
from research.paired_erasure import grade, recount


def test_all_paired_histograms_from_anonymous_counts_only():
    codes = ["0110", "1101", "0010", "1001", "1100", "0011"]
    rng = np.random.default_rng(95)
    rows = [
        {
            a: {v: str(rng.choice(codes)) for v in grade.PRIMARY + grade.OTHER}
            for a in ("across", "address")
        }
        for _ in range(358)
    ]
    r = grade.matrix(rows)
    assert set(recount.check(r)) == set(grade.PRIMARY)
    other = deepcopy(r)
    other["visible"]["difference"]["ci"][0] = 1
    with pytest.raises(ValueError):
        recount.check(other)
