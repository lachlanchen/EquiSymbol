import pytest
import torch
from research.answer_address import restore as r, train


def test_no_changes_in_optimizer_loop():
    assert r.loop_tree(r.complete) == r.loop_tree(train.main)


def test_band():
    # Two prompt cells and a page of two. Both possible starts are owned.
    x = torch.tensor(
        [[-1e30, -1e30, -1e30, -1e30, 0.0, 0.0, 0.0, -torch.inf]]
    ).log_softmax(-1)
    sz = torch.tensor([[2, 2]])
    zone = torch.tensor([[0, 2]])
    assert r.valid_quote(x, sz, zone, 2) == 1
    for at, val in [
        (7, -1e30),
        (4, -torch.inf),
        (4, torch.nan),
        (6, torch.inf),
        (6, -3.0),
    ]:
        y = x.clone()
        y[0, at] = val
        with pytest.raises(AssertionError):
            r.valid_quote(y, sz, zone, 2)


def test_unowned_starts_have_finite_sentinel():
    sample = torch.tensor([[0.0, 0.0, -1e30, -1e30]]).log_softmax(-1)
    assert r.valid_quote(sample, torch.tensor([[0, 2]]), torch.tensor([[0, 1]]), 2) == 0
