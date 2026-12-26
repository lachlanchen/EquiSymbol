"""A logging control must not change the shape of the production reduction."""

import pytest
import torch
from equisymbol.visual_dialogue import writing_span as w
from research.writing_span.replay import Measurements
from test_writing_span import setup_reader


@pytest.mark.parametrize("keep", [False, True])
def test_only_one_column(monkeypatch, keep):
    plane, blocks, net, coeff, x = setup_reader()
    baseline = w.Line(plane, coeff)
    unit = Measurements(plane, coeff, -coeff, keep_features=keep)
    log = []
    old = w.scores

    def note(hidden, weights):
        log.append(tuple(weights.shape))
        return old(hidden, weights)

    monkeypatch.setattr(w, "scores", note)
    with torch.inference_mode():
        with baseline.apply_to(net) as a:
            original = blocks(x)
        with unit.apply_to(net) as b:
            observed = blocks(x)
            assert torch.equal(b.values, a.values)
            assert len(log) == 2
        assert torch.equal(original, observed)
        assert b is unit.latest and torch.equal(b.values[:, 0], a.values[:, 0])
        assert torch.equal(b.values[:, 1], -a.values[:, 0])
        assert (b.features is not None) is keep
        assert log == [(1, w.PARAMETERS)] * 3
