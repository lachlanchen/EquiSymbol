from types import SimpleNamespace
import pytest
import torch
from radial.ilm import grid
from radial.ilm.interaction import difference, cosine
from radial.ilm.language import Input
from radial.stream_folio import Folio, Glyph


def dense(x):
    q, s = x.shape[-3:-1]
    rows = x.unsqueeze(-2) - x.unsqueeze(-3)
    rect = rows.unsqueeze(-4) - rows.unsqueeze(-5)
    return rect / (q * (q - 1) * s * (s - 1)) ** 0.5


@pytest.mark.parametrize("shape", [(2, 2, 1), (2, 5, 4, 3), (2, 3, 7, 8, 4)])
def test_jacobian_and_metric(shape):
    rng = torch.Generator().manual_seed(88)
    a, b = [torch.randn(shape, dtype=torch.double, generator=rng, requires_grad=True) for _ in range(2)]
    x, y = dense(a).flatten(-5), dense(b).flatten(-5)
    expected = 1.0 - torch.nn.functional.cosine_similarity(x, y, dim=-1, eps=1.0e-6)
    val = grid.align(a, b)
    torch.testing.assert_close(val, expected)
    for u, v in zip(
        torch.autograd.grad(val.sum(), (a, b)), torch.autograd.grad(expected.sum(), (a, b)), strict=True
    ):
        torch.testing.assert_close(u, v)
    torch.testing.assert_close(grid.interactions(a).square().sum(), x.square().sum())
    z = grid.project(b)
    torch.testing.assert_close(grid.project(z), z)
    torch.testing.assert_close(grid.align(a, b + a.mean(-3, True) + b.mean(-2, True)), val)


def test_four_terms_include_clamped_direction():
    for mult in (0.0, 1.0e-11, 1.0e-6, 1.0):
        a = torch.randn(9, 2, 2, 8, dtype=torch.double) * mult
        b = torch.randn_like(a)
        torch.testing.assert_close(grid.align(a, b).float(), 1.0 - cosine(difference(a), difference(b)))
    assert grid.align(a.bfloat16(), b.half()).dtype == torch.float32


def test_pool_and_source_gradient():
    y = (
        torch.tensor([[[0.0, 4.0, 2.0, 5.0, 6.0], [7.0, 9.0, 0.0, 8.0, 4.0]]])
        .transpose(1, 2)
        .requires_grad_(True)
    )
    z = grid.pool(y, [(3, 4), (0, 2)])
    assert z.tolist() == [[[5.0, 8.0], [2.0, 8.0]]]
    z.sum().backward()
    assert y.grad[0, :, 0].tolist() == [0.5, 0.5, 0.0, 1.0, 0.0]
    with pytest.raises(ValueError):
        grid.pool(y, [(3, 4), (0, 4)])


def test_shared_windows_and_regions():
    layer = Input()
    g = Glyph(1, 1, b"\0\0\0\xff")
    q = Folio((g,))
    p = Folio((g,) * 1034)

    def states(question, page, *, kind):
        assert not any(question.doc.readings)
        return SimpleNamespace(
            positions=tuple(range(len(page))),
            values=torch.tensor([[len(page), len(question)]] * len(page), dtype=torch.float32),
        )

    api = SimpleNamespace(context=SimpleNamespace(encode=states), stream=layer.stream)
    table = grid.encode(api, [q, Folio((g,) * 90)], p)
    assert table.cells.shape == (2, len(p), 2) and max(table.coverage) >= 2
    assert all(b - a <= 870 for a, b in table.windows)
    assert torch.equal(table.cells[0, :, 0], table.cells[1, :, 0])
    assert table.regions([(0, 3), (100, 200)])[1, 0, 1] == 90.0
    with pytest.raises(ValueError):
        grid.encode(api, "q", p)
    with pytest.raises(ValueError):
        grid.encode(api, [q], p)


def test_shapes():
    for shape in ((2, 3), (1, 3, 5), (3, 0, 4), (3, 2, 0)):
        with pytest.raises(ValueError):
            grid.project(torch.zeros(shape))
    with pytest.raises(ValueError):
        grid.project(torch.zeros(2, 2, 2, dtype=torch.long))
    with pytest.raises(ValueError):
        grid.align(torch.rand(2, 2, 1), torch.rand(3, 2, 1))
    with pytest.raises(ValueError):
        grid.align(torch.rand(2, 2, 1), torch.rand(2, 2, 1), eps=0)
