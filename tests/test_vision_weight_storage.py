import torch
from torch import nn
from torch.nn import functional as F
from radial.vision_weight_storage import FrozenLinear, unpack


def test_raster_decoder_frozen_linear_adjoint_and_zero_row():
    torch.manual_seed(37)
    base = nn.Linear(19, 13, bias=True, dtype=torch.bfloat16).requires_grad_(False)
    base.weight[0].zero_()
    packed = FrozenLinear(base)
    qweight = unpack(packed.codes, packed.scales, base.weight.dtype)
    assert torch.count_nonzero(qweight[0]) == 0
    for batch in ((1, 19), (3, 5, 19)):
        x = torch.randn(batch, dtype=torch.bfloat16, requires_grad=True)
        y = packed(x)
        target = torch.randn_like(y)
        expected = F.linear(x, qweight, base.bias)
        torch.testing.assert_close(y, expected, atol=0, rtol=0)
        a, = torch.autograd.grad(y, x, target)
        b, = torch.autograd.grad(expected, x, target)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert not list(packed.parameters())
