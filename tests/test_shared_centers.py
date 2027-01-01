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
