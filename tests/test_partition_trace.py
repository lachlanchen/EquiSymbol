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
