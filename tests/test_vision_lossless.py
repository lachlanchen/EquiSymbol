import torch
from torch import nn
from radial.vision_lossless import ExactLinear,encode,decode


def test_every_bf16_bit_pattern_and_odd_tail():
    for size in (65536,65535,1):
        words=torch.arange(size,dtype=torch.int32).to(torch.int16)
        value=words.view(torch.bfloat16)
        restored=decode(encode(value),value.shape)
        assert torch.equal(restored.view(torch.int16),words)


def test_lossless_adjoint_includes_bias_and_noncontiguous_inputs():
    torch.manual_seed(27)
    base=nn.Linear(19,11,dtype=torch.bfloat16).requires_grad_(False)
    saved=ExactLinear(base)
    x=torch.randn(5,3,19,dtype=torch.bfloat16).transpose(0,1).requires_grad_()
    a,b=base(x),saved(x)
    assert torch.equal(a,b)
    delta=torch.randn_like(a)
    ga,=torch.autograd.grad(a,x,delta)
    gb,=torch.autograd.grad(b,x,delta)
    assert torch.equal(ga,gb)


def test_native_saved_matrix_view_for_strided_sequences():
    from radial.vision_lossless_native import NativeExactLinear
    torch.manual_seed(71)
    linear = nn.Linear(19, 13, dtype=torch.bfloat16).requires_grad_(False)
    layer = NativeExactLinear(ExactLinear(linear))
    x = torch.randn(3, 2, 19, dtype=torch.bfloat16).transpose(0, 1).requires_grad_()
    left, right = linear(x), layer(x)
    assert torch.equal(left, right)
    g = torch.randn_like(left)
    assert torch.equal(torch.autograd.grad(left, x, g)[0], torch.autograd.grad(right, x, g)[0])
