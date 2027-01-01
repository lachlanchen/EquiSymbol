import torch
from research.shared_centers.fit import Separate, inventory
from equisymbol.phrase_reader import Reader, Field


def test_one_address_per_dense_row():
    weights = torch.arange(72, dtype=torch.float32).view(12, 6)
    dense = Separate(weights)
    cells = torch.tensor([4, 1, 8, 1])
    assert torch.equal(dense(cells), weights[cells])
    assert dense.codes.numel() == 0 and set(dense.state_dict()) == {"weight"}
    dense(cells).sum().backward()
    assert torch.all(dense.weight.grad[1] == 2) and torch.all(dense.weight.grad[0] == 0)


def test_charge_address_bytes_and_zero_only_appearance():
    torch.manual_seed(1)
    n = 260
    reader = Reader(n).eval()
    normal = inventory(reader)
    assert normal["assignments"] == n * 96
    field = Field(
        torch.tensor([[2, 7, 1]]),
        torch.tensor([[0, 0, 1, 1]]),
        torch.rand(1, 4, 384),
        torch.rand(1, 4, 18),
        torch.tensor([[2, 2]]),
    )
    hidden = field._replace(optics=torch.zeros_like(field.optics))
    a, b, c = reader.features(field)
    x, y, z = reader.features(hidden)
    assert torch.equal(a, x) and torch.equal(b, y) and not torch.equal(c, z)
    reader.book = Separate(torch.rand(n, 384))
    alt = inventory(reader)
    assert alt["assignments"] == 0
    assert (
        alt["floating"] - alt["groups"]["book"]
        == normal["floating"] - normal["groups"]["book"]
    )
    assert alt["groups"]["book"] == n * 384


def test_resample_indivisible_articles():
    from research.shared_centers.grade import report, MEASURES, MODES

    rows = []
    for k in range(5):
        for j in range(2):
            scores = {}
            for mode in MODES:
                # Two multi-page articles with a single underperforming mode.
                hit = int(mode != "blind" or j == 0)
                scores[mode] = {
                    x: dict(exact=hit, f1=hit, missing=False, bounds=[hit, hit + 1])
                    for x in MEASURES
                }
            rows.append(dict(pid=str(k), side=j, group=k // 2, scores=scores))
    x = report(rows)
    assert x["titles"] == 3 and x["questions"] == 10
    assert x["arms"]["blind"]["print"]["both"] == 0
    assert x["paired"]["shared_minus_dense"]["print"]["ci"] == [0, 0]
    assert x["paired"]["shared_minus_blind"]["print"] == dict(
        losses=0, gains=5, different_intervals=5, mean=0.5, ci=[0.5, 0.5]
    )


def test_motion_bound_exact_and_opposition():
    from research.shared_centers.geometry import measure

    addr = torch.zeros(4, 1, dtype=torch.uint8)
    visited = torch.tensor([True, True, False, False])
    for direction, expected in ((1, 0.5), (-1, 0)):
        grad = torch.tensor([1, direction, 0, 0], dtype=torch.double).reshape(4, 1, 1)
        result = measure(grad, addr, visited, torch.tensor([[1 + direction]]), 1)
        assert result["retained"] == expected and result["limit"] == 0.5
        assert result["split_gain"] == expected
