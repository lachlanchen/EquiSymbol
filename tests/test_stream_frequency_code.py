import torch
import pytest
from radial.stream_frequency_code import FrequencyCode
from radial.stream_impressions import Sharpen


@pytest.mark.parametrize("direct", [[], [0, 3, 13, 5, 8]])
def test_including_bias_and_every_parameter(direct):
    torch.manual_seed(46)
    m = FrequencyCode(direct, n=21, base=5).double()
    x = m.features_of(torch.randint(256, (9, 256), dtype=torch.uint8))
    target = torch.tensor([0, 2, 3, 8, 13, 5, 6, 18, 19])
    a = m.multiply(x)
    b = m.combine(m.components(x))
    torch.testing.assert_close(a, b, rtol=0, atol=2e-14)
    if direct:
        torch.testing.assert_close(b[:, direct], m.own(x))
    for i in set(range(21)) - set(direct):
        keys = m.code[i] + 5 * torch.arange(4)
        torch.testing.assert_close(b[:, i], m.head(x)[:, keys].sum(1))
    variables = (x, *m.parameters())

    def grad(y):
        return torch.autograd.grad(
            torch.nn.functional.cross_entropy(y, target), variables, retain_graph=True
        )

    for u, v in zip(grad(a), grad(b), strict=True):
        torch.testing.assert_close(u, v, rtol=1e-11, atol=1e-13)


def test_own_row_blocks_embedding_gradients():
    m = FrequencyCode([1, 2, 3], n=8, base=3)
    x = torch.randn(2, 256)
    m.multiply(x)[:, 1].sum().backward()
    assert not m.head.weight.grad.any() and not m.head.bias.grad.any()
    assert m.own.bias.grad.tolist() == [2.0, 0.0, 0.0]


def test_equal_draw_and_same_code():
    torch.manual_seed(2)
    a = FrequencyCode([], n=8, base=3)
    torch.manual_seed(2)
    b = Sharpen("compact", n=8, base=3)
    p = torch.randint(256, (31, 256), dtype=torch.uint8)
    assert torch.equal(a(p), b(p))
    assert a.sizes()["total"] == b.sizes()["total"]
    with pytest.raises(ValueError):
        a.combine(torch.randn(2, 13))


@pytest.mark.parametrize("bad", [[5, 6, 5], [True], [1, 1.0], [9], [-1], list(range(8))])
def test_no_duplicate_or_wrong_addresses(bad):
    with pytest.raises(ValueError):
        FrequencyCode(bad, n=8, base=3)
