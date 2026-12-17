"""One pass over the pairs of rotating visual features. CUDA only."""

from __future__ import annotations
import torch
import triton
import triton.language as tl


@triton.jit
def _paired_turns(QKV, CS, Out, T, H: tl.constexpr, BLOCK: tl.constexpr):
    # Inputs are [1, time, 3, heads, 64] and [2, 1, time, 1, 32].
    # Outputs are [2, 1, time, heads, 64]. V is not copied.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = tl.program_id(1)
    pair = i % 32
    t = i // (H * 32)
    head = i // 32 % H
    active = t < T
    k = (3 * t + j) * H * 64 + 64 * head + pair
    u = (j * T + t) * H * 64 + 64 * head + pair
    a = tl.load(QKV + k, active, 0.0).to(tl.float32)
    b = tl.load(QKV + k + 32, active, 0.0).to(tl.float32)
    c = tl.load(CS + t * 32 + pair, active, 0.0).to(tl.float32)
    s = tl.load(CS + (t + T) * 32 + pair, active, 0.0).to(tl.float32)
    # Force every product to round before adding, just like the eager operator.
    ac = (a * c).to(tl.bfloat16).to(tl.float32)
    bs = (b * s).to(tl.bfloat16).to(tl.float32)
    bc = (b * c).to(tl.bfloat16).to(tl.float32)
    a_s = (a * s).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + u, (ac - bs).to(tl.bfloat16), active)
    tl.store(Out + u + 32, (bc + a_s).to(tl.bfloat16), active)


def turns(x, phases):
    if (
        x.ndim != 5
        or x.shape[0] != 1
        or x.shape[2] != 3
        or x.shape[-1] != 64
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not phases.is_contiguous()
        or phases.device != x.device
        or phases.dtype != x.dtype
    ):
        raise ValueError("Expected contiguous BF16 projections and phases")
    _, t, _, h, _ = x.shape
    if h not in (4, 8) or not 1 <= t <= 960 or phases.shape != (2, 1, t, 1, 32):
        raise ValueError("Unsupported time or head configuration")
    y = x.new_empty((2, 1, t, h, 64))
    _paired_turns[(triton.cdiv(t * h * 32, 256), 2)](
        x, phases, y, t, h, 256, num_warps=4, enable_fp_fusion=False
    )
    return y[0], y[1], x[:, :, 2]
