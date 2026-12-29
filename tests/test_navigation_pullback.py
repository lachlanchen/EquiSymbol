"""Exercise exact and weak lessons, invalid slots and same-text repetitions."""

import torch
from research.reading_navigation.derivatives import compare


def test_pullback():
    g = torch.Generator().manual_seed(9)
    logits = tuple(torch.randn(*dims, generator=g) for dims in [(8,), (8, 4), (8, 4)])
    bias = torch.randn(5, generator=g)
    lengths = torch.tensor([2, 5])
    hits = torch.zeros(2, 4, 4, dtype=torch.bool)
    hits[0, 0, :3] = True
    hits[0, 3, 0] = True
    overlaps = torch.tensor([[2, 0, 0, 2], [1, 1, 0, 0]])
    valid = torch.tensor([[True] * 4, [True, True, False, True]])
    sizes = torch.tensor([[4, 2, 3, 2], [2, 4, 1, 1]])
    rows, diff = compare(
        logits, bias, (4, None, None, None, None, lengths, hits, overlaps, valid, sizes)
    )
    assert rows[0] == dict(answers=4, routes=22, hit_windows=2)
    assert rows[1]["answers"] == 0
    assert max(diff["maximum_difference"]) < 1e-14
    assert max(diff["common_shift"]) < 1e-14
