from itertools import product
import numpy as np
import pytest
import torch
from equisymbol.context_weights import Condition, PAD, CLASSES
from equisymbol.shared_phrases import Policy, signs, matches
from research.shared_phrases.verify import diagonal


def test_all_codes():
    x = signs()
    assert x.shape == (31, 32)
    assert torch.equal(x @ x.T, 32 * torch.eye(31))
    assert torch.equal(x.sum(1), torch.zeros(31))


def test_small_exhaustive_and_capped():
    for p in product(range(3), repeat=4):
        for q in product(range(3), repeat=3):
            truth = []
            for start in range(3):
                lengths = []
                for pos in range(4):
                    n = 0
                    for a, b in zip(p[pos:], q[start:]):
                        if not a or a != b:
                            break
                        n += 1
                    lengths.append(n)
                truth.append(max(lengths))
            assert matches(p, q) == diagonal(np.array(p), q) == truth
    q = [CLASSES] * 42 + [0] + [CLASSES]
    assert matches(q, q) == [min(30, 42 - i) for i in range(42)] + [0, 1]
    assert matches([23, 0, 12], [23, 0, 12]) == [1, 0, 1]
    for bad in ([-1], [PAD], [65537], [1.3], [], [[4]]):
        with pytest.raises(ValueError):
            matches([2], bad)


def test_renaming():
    page = [101, 23, 47, 23, 101, 21, 0]
    q = [23, 47, 23, 101, 0]

    def shift(arr):
        return [(CLASSES - i + 1 if i else 0) for i in arr]

    assert matches(page, q) == matches(shift(page), shift(q)) == [4, 3, 2, 1, 0]
    # Reversal preserves a palindromic matched region.
    assert matches(page, q) == matches(page[::-1], q)
    page[0] = 13
    assert matches(page, q) != matches(page[::-1], q)


def test_load_and_pad():
    torch.manual_seed(43)
    orig = Condition()
    torch.manual_seed(43)
    net = Policy().eval()
    net.load_state_dict(orig.state_dict(), strict=True)
    assert sum(x.numel() for x in net.parameters()) == 529953
    ask = torch.tensor([[1, 2, 0], [1, 2, 1]])
    scene = np.array([1, 2, 1])
    score, trace = net.observe(scene, ask[0].numpy())
    assert trace == [2, 1, 0]
    padded = net(torch.tensor([[2, 1, 0, PAD]]), torch.tensor([[1, 2, 0, PAD]])).item()
    assert padded == pytest.approx(score, abs=2e-6)
    net.train()
    net(torch.tensor([trace, [3, 2, 1]]), ask).sum().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()
    )
