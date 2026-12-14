import pytest
import torch

from radial.stream_field_search import BASE, SIZE, cpu
from radial.stream_impressions import symbols, mode_score


def check(fields, overrides):
    x = fields.contiguous()
    assigned = torch.tensor(overrides, dtype=torch.int32)
    short = cpu(x, assigned)
    shared = mode_score(x[:, : 4 * BASE].reshape(-1, 4, BASE), symbols())
    shared[:, assigned.long()] = x[:, 4 * BASE :]
    best, index = shared.max(1)
    assert torch.equal(index, short.indices)
    assert torch.equal((shared == best[:, None]).sum(1), short.selection[:, 1])
    assert torch.equal(best, short.scores[:, 0])
    assert (short.scores[:, 1] < best).all()
    return short


def test_mixed_tables_and_ties():
    rng = torch.Generator().manual_seed(8123330)
    for n in (0, 1, 2048):
        where = torch.randperm(SIZE, generator=rng)[:n].tolist()
        scores = torch.randn(72, BASE * 4 + n, generator=rng)
        check(scores, where)
        check(scores.round(), where)
    tied = check(torch.zeros(2, BASE * 4 + 2), [0, SIZE - 1])
    assert tied.selection.tolist() == [[0, SIZE, SIZE, BASE]] * 2


def test_one_drawing_and_forced_tie():
    a = torch.full((3, 4 * BASE + 2), -8.0)
    location = 24123
    for h, v in enumerate(symbols()[location]):
        a[:, h * BASE + v] = 1.0
    a[:, BASE * 4 :] = torch.tensor([[5.0, 5.0], [4.0, 4.0], [3.0, 3.0]])
    first = check(a, [SIZE - 1, 3])
    assert first.indices.tolist() == [3, 3, location]
    assert first.selection[:, 1].tolist() == [2, 3, 1]
    assert first.selection[0, 3].item() == 0
    replaced = check(a, [location, 3])
    assert replaced.indices.tolist() == [3, 3, 3]
    assert replaced.selection[:, 1].tolist() == [2, 2, 2]


def test_monotone_rounding_and_addition_order():
    a = torch.full((2, 4 * BASE + 1), -(2.0**26))
    for j, x in enumerate(symbols()[1234]):
        a[:, j * BASE + x] = torch.tensor([2.0**24, 1.0, -(2.0**24), 2.0**-140])[j]
    a[1, 3 * BASE : 4 * BASE] = 2.0**-140
    a[:, 4 * BASE] = 0.0
    result = check(a, [0])
    assert result.indices.tolist() == [1234, 1234]


def test_invalid_input_is_refused():
    x = torch.zeros(1, 4 * BASE + 2)
    for a in ([5, 5], [0, SIZE], [-1, 0]):
        with pytest.raises(ValueError):
            cpu(x, torch.tensor(a, dtype=torch.int32))
    for y in (
        x.double(),
        x * torch.nan,
        x + torch.inf,
        x + torch.finfo(x.dtype).max,
        -x[:, 1:],
        x.clone()._neg_view(),
    ):
        with pytest.raises(ValueError):
            cpu(y, torch.tensor([0, 1], dtype=torch.int32))


@pytest.mark.parametrize("pair", [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
def test_each_pair_recovers_at_field_edges(pair):
    chosen = torch.tensor([0, BASE - 1, BASE, BASE * 194 - 1, SIZE - 1])
    digits = symbols()[chosen]
    fields = torch.zeros(len(chosen), BASE * 4)
    for k in pair:
        fields[torch.arange(len(chosen)), k * BASE + digits[:, k]] = 1.0
    result = check(fields, [])
    assert torch.equal(result.indices, chosen)
    assert result.selection[:, 1].tolist() == [1] * len(chosen)
    assert result.selection[:, 3].tolist() == [1] * len(chosen)


def test_reject_unaligned_storage():
    with pytest.raises(ValueError):
        cpu(torch.zeros(1, BASE * 4 + 2), torch.frombuffer(bytearray(9), dtype=torch.int32, offset=1))
