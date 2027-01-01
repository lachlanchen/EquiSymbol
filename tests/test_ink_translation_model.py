"""Numerical invariants of a decoder whose output is addressed before reuse."""

import torch
import pytest

from equisymbol.ink_translation.model import Writer, repair_loss


@pytest.mark.parametrize("lexical", [False, True])
def test_incremental_is_same_as_causal(lexical):
    torch.manual_seed(57)
    n = 37
    model = (
        Writer(n, n, legacy=lexical, d=32, h=4, depth=2, context=150).double().eval()
    )
    src = torch.tensor([[1, 2, 3, 4, 5], [1, 5, 2, 3, 36 if lexical else 0]])
    token = src.new_full((2, 1), 36 if lexical else 0)
    observation, mask = model.encode(src)
    caches = [{}, {}]
    for i in range(10):
        now = model.decoder(token[:, -1:], mask, observation, caches, i)
        full = model.decoder(token, mask, observation)
        torch.testing.assert_close(now, full[:, -1:], rtol=1e-10, atol=1e-10)
        token = torch.cat([token, torch.randint(1, 30, (2, 1))], dim=1)
    replies = model.free(src, lambda w: w, limit=16)
    repeat = model.free(src[:1], lambda w: w, limit=16)
    assert torch.equal(replies[:1, : repeat.size(1)], repeat)


def test_stop_is_read_and_no_forced_end():
    m = Writer(10, 12, d=16, h=1, depth=1).eval()
    src = torch.tensor([[1, 5, 2]])
    m.bias.data[8] = 1000
    feedback = []

    def film(w):
        feedback.append(w.item())
        return torch.ones_like(w) if len(feedback) == 2 else w

    assert m.free(src, film, 7).tolist() == [[8, 1]]
    assert feedback == [8, 8]
    assert m.free(src, lambda w: w, 7).tolist() == [[8] * 7]
    with pytest.raises(ValueError):
        m.train().free(src, lambda w: w)


def test_two_different_damaged_boundaries():
    v = torch.tensor(
        [[[2.0, 1.0], [0, 1.0], [0.0, 1.0], [0.0, 0.0]]], requires_grad=True
    )
    y = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [0.0, 2.0]]], requires_grad=True)
    sections = torch.tensor([[0, 2, 1, 3]])
    loss = repair_loss(v, y, sections)
    assert loss.item() == 1.0
    loss.backward()
    assert y.grad is None and v.grad[0, 0].abs().sum() == 0 and v.grad[0, 1, 0] < 0
