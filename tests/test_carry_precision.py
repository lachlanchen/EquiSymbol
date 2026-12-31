import pytest
import torch
from research.carried_answer.restore import quote_test, INTERVAL


def fixture():
    sizes = torch.tensor([[0, 900]])
    bounds = torch.tensor([[0, 900]])
    band = torch.arange(INTERVAL)[None, :] + torch.arange(900)[:, None]
    raw = torch.zeros_like(band, dtype=torch.float32)
    raw.masked_fill_(band >= 900, float("-inf"))
    raw[0, 0] = 15.0
    return raw.reshape(1, -1), sizes, bounds


def test_concentration():
    raw, sizes, bounds = fixture()
    result = quote_test(raw, raw.log_softmax(-1), sizes, bounds)
    assert result["masks"] == INTERVAL * (INTERVAL - 1) // 2
    assert result["precise"][0] < 1e-11 and result["residual"][0] < 1e-11


def test_corrupt_forecast():
    raw, sizes, bounds = fixture()
    with pytest.raises(AssertionError):
        quote_test(raw, raw.log_softmax(-1) + 0.01, sizes, bounds)


def test_bad_end():
    raw, sizes, bounds = fixture()
    raw[0, -1] = 1.0
    with pytest.raises(AssertionError):
        quote_test(raw, raw.log_softmax(-1), sizes, bounds)
