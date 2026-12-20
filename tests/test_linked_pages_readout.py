from io import BytesIO
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from research.linked_pages import readout as r


def test_exact_lift_roundtrip_and_single_record():
    with BytesIO() as stream:
        watch = r.Observe(stream)
        scores = torch.arange(2 * r.surface.SIZE).view(2, -1).bfloat16().float()
        watch(0, scores)
        watch(1, scores)
        assert watch.calls == 2
        stream.seek(0)
        for row in scores:
            np.testing.assert_array_equal(r.restore(stream), row.numpy())
        with pytest.raises(EOFError):
            r.restore(stream)
        scores[0, 3] = 0.1
        with pytest.raises(ArithmeticError):
            watch(0, scores)
        with pytest.raises(ValueError):
            r.restore(BytesIO(b"01"))


def test_true_winner_and_blank_legal_stops():
    v = np.zeros(r.surface.SIZE, dtype="f")
    v[-1] = 10
    dec = SimpleNamespace(ties=1)
    out = SimpleNamespace(feedback=[r.surface.STOPS[0]], decisions=[dec])
    v[out.feedback[0]] = 4
    r.check(v, out)
    v[0] = 5
    with pytest.raises(ArithmeticError):
        r.check(v, out)
    v[0] = 4
    with pytest.raises(ArithmeticError):
        r.check(v, out)
