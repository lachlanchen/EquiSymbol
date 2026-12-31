"""Attribute only the normalization error that the original scores reproduce."""

from types import SimpleNamespace as Record

import pytest
import torch
from torch.nn import functional as F

from research.retained_actions.audit_partition import Trace, check_partition


def probe():
    raw = torch.full((2, 92000), -15.25)
    raw[0, 0] = 0
    raw[1, :100] = -2
    with Trace() as monitor:
        observed = F.log_softmax(raw, -1)
    assert monitor.extract(observed) is raw
    kind = torch.tensor([0.8, 0.2])
    weights = torch.tensor([0.75, 0.25])
    output = Record(
        log_kind=kind.log()[None], log_view=weights.log()[None], log_quote=observed
    )
    total = 0.2 + 0.8 * float(weights.double() @ observed.double().exp().sum(1))
    return output, total, raw, observed


def test_quote_rounding():
    out, total, raw, seen = probe()
    result = check_partition(out, total, raw, seen)
    assert result["failed"] == (abs(total - 1) >= 4e-5)
    assert abs(result["corrected"]) < 1e-8
    assert result["traced"] == pytest.approx(total - 1, abs=1e-8)


def test_different_origin_and_nonquote_mistake():
    out, total, raw, seen = probe()
    with pytest.raises(AssertionError):
        check_partition(out, total + 0.00006, raw, seen)
    with pytest.raises(AssertionError):
        check_partition(out, total, raw.flip(1), seen)


def test_release_recording_on_error():
    original = F.log_softmax
    with pytest.raises(RuntimeError):
        with Trace():
            raise RuntimeError("stopped")
    assert F.log_softmax is original


@pytest.mark.parametrize(
    ("quoted", "raw"), [(True, 0.62), (False, 0.29), (True, 0.7000003)]
)
def test_quote_branch_preserved_in_service_quotient(quoted, raw):
    import numpy as np
    from research.retained_actions.audit_partition import observed_score

    numeric = np.array([0.29, 0.0100001])
    denominator = 0.7 + numeric.sum()
    total = 0.70004 + numeric.sum()
    yes = 0.99
    reported = yes * (min(0.7, raw) if quoted else raw) / denominator
    args = dict(
        total=total,
        quote_prior=0.7,
        numeric=numeric,
        is_quote=quoted,
        raw=raw,
        yes=yes,
        restored=raw * yes / total,
    )
    checked = observed_score(**args, reported=reported)
    assert checked["old_difference"] > 1e-10 and checked["served_error"] < 1e-16
    assert checked["clipped"] == (quoted and raw > 0.7)
    with pytest.raises(AssertionError):
        observed_score(**args, reported=yes * raw)
    with pytest.raises(AssertionError):
        observed_score(**args, reported=yes * raw / total)
