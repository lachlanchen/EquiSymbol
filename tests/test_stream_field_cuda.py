"""Fused mode checks. The main run also subjects every GPU variant to these inputs."""

import pytest
import torch


def test_compile_without_device():
    triton = pytest.importorskip("triton")
    from radial.stream_field_cuda import _mode, BASE, SIZE, OWN
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    for early in [False, True]:
        sig = dict(zip(_mode.arg_names, ["*fp32", "*i32", "*u8", "*i32", "*fp32"] + ["constexpr"] * 4))
        src = ASTSource(_mode, signature=sig, constexprs=dict(N=SIZE, P=BASE, L=OWN, EARLY=early))
        a = triton.compile(src, target=GPUTarget("cuda", 89, 32), options={"num_warps": 4})
        ptx = a.asm["ptx"]
        assert "add.rn.f32" in ptx
        assert ".ftz." not in ptx


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_compiled_kernels_and_illegal_assignments():
    from research.measure_stream_field_search import fixture
    from radial.stream_field_cuda import CudaSearch, SIZE, OWN, BASE, require

    for invalid in (
        torch.zeros(OWN),
        torch.zeros(OWN, dtype=torch.int32),
        torch.arange(OWN) + SIZE,
        torch.arange(OWN - 1),
    ):
        with pytest.raises(ValueError):
            CudaSearch(invalid.cuda())
    lookup = CudaSearch(torch.arange(OWN).cuda())
    finite = torch.full((1, 4 * BASE + OWN), -1.0, device="cuda")
    assert fixture(lookup, lookup.places, "cuda")["checked"] > 0
    for early in [False, True]:
        require(lookup(finite, early))
        for x in [finite * float("inf"), finite * float("nan"), finite * 1.0e38]:
            with pytest.raises(ValueError):
                require(lookup(x, early))
