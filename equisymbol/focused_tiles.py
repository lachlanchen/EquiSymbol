"""Winner, normalizer and asked probabilities. No dense value projection."""

import torch
import triton
import triton.language as tl
from .alphabet_tiles import ROWS, COLUMNS, parts, _agreements

STRIDE = 3


@triton.jit(do_not_specialize=["M"])
def _blocks(
    X,
    K,
    Scale,
    Work,
    M,
    N: tl.constexpr,
    P: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    W: tl.constexpr,
):
    # Each part starts on a live tile. The strided enumeration visits every
    # class exactly once, also when the very last block is incomplete.
    group = tl.program_id(0)
    row = tl.program_id(1) * R + tl.arange(0, R)
    key = tl.arange(0, 256)
    x = tl.load(X + row[:, None] * 256 + key[None, :], row[:, None] < M, 0.0)
    scale = tl.load(Scale).to(tl.float32)
    high = tl.full((R,), -float("inf"), tl.float32)
    winner = tl.full((R,), N, tl.int32)
    denom = tl.zeros((R,), tl.float32)

    for block in range(group, tl.cdiv(N, C), P):
        col = block * C + tl.arange(0, C)
        k = tl.load(K + col[:, None] * 256 + key[None, :], col[:, None] < N, 0.0)

        # Round the dot as in the original half GEMM before logit scaling.
        z = tl.dot(x, tl.trans(k)).to(tl.float16).to(tl.float32) * scale
        z = tl.where(col[None, :] < N, z, -float("inf"))
        tile_max = tl.max(z, 1)
        index = tl.min(tl.where(z == tile_max[:, None], col[None, :], N), 1)
        better = (tile_max > high) | ((tile_max == high) & (index < winner))
        winner = tl.where(better, index, winner)
        new_high = tl.maximum(tile_max, high)
        adjust = tl.exp(high - new_high)
        numerator = tl.exp(z - new_high[:, None])
        denom = denom * adjust + tl.sum(numerator, 1)

        high = new_high

    dst = Work + (row * P + group) * W
    tl.store(dst, high, row < M)
    tl.store(dst + 1, denom, row < M)
    tl.store(dst + 2, winner.to(tl.float32), row < M)


@triton.jit(do_not_specialize=["M"])
def _merge(
    Work,
    Slots,
    Gaps,
    Which,
    Out,
    Normalizer,
    M,
    N: tl.constexpr,
    P: tl.constexpr,
    W: tl.constexpr,
    Threshold: tl.constexpr,
):
    i = tl.program_id(0)
    part = tl.arange(0, P)
    src = Work + (i * P + part) * W
    peaks = tl.load(src)
    sums = tl.load(src + 1)
    ids = tl.load(src + 2).to(tl.int32)
    high = tl.max(peaks, 0)
    index = tl.min(tl.where(peaks == high, ids, 2147483647), 0)
    factor = tl.exp(peaks - high)
    denom = tl.sum(factor * sums, 0)

    gap = tl.load(Gaps + i).to(tl.int1)
    confidence = tl.where(gap, 1.0, 1.0 / denom)
    which = tl.where(gap, 0, index)
    # The inactive sentinel guards an invalid input with a nonfinite score.
    # The Python caller checks all masses before returning a field.
    valid = (which >= 0) & (which < N) & (denom >= 1.0)
    slot = tl.load(Slots + which, valid, -1)
    chosen = ((slot > 0) & (confidence >= Threshold)) | gap
    tl.store(Which + i, which)

    tl.store(Out + i, which.to(tl.float32))
    tl.store(Out + M + i, tl.where(chosen, slot, -1).to(tl.float32))
    tl.store(Out + 2 * M + i, tl.where(valid, confidence, float("nan")))
    tl.store(Normalizer + i, high)
    tl.store(Normalizer + M + i, denom)


def selected(x, keys, scale, slots, gaps, query, keep, threshold):
    """A compact contraction called from a validated fixed-shape CUDA graph."""
    m, n, q = len(x), len(keys), len(query)
    device = x.device
    if device.type != "cuda" or not (0 < m <= 960 and 0 < q <= 960 and 0 <= threshold <= 1):
        raise ValueError("Expected bounded CUDA inputs")
    for v, d, shape in (
        (x, torch.float16, (m, 256)),
        (keys, torch.float16, (n, 256)),
        (scale, torch.float32, ()),
        (slots, torch.int64, (n,)),
        (gaps, torch.bool, (m,)),
        (query, torch.int64, (q,)),
        (keep, torch.bool, (q,)),
    ):
        if v.dtype != d or v.shape != shape or v.device != device or not v.is_contiguous():
            raise ValueError("Invalid optical tensor")
    groups = parts(n)
    work = torch.empty((m, groups, STRIDE), device=device, dtype=torch.float32)
    norm = torch.empty((2, m), device=device, dtype=torch.float32)
    which = torch.empty(m, device=device, dtype=torch.long)
    out = torch.empty((3 + q, m), device=device, dtype=torch.float32)
    grid = triton.cdiv(m, ROWS)
    _blocks[(groups, grid)](
        x, keys, scale, work, m, n, groups, ROWS, COLUMNS, STRIDE, num_warps=4, num_stages=1
    )
    _merge[(m,)](
        work,
        slots,
        gaps,
        which,
        out,
        norm,
        m,
        n,
        groups,
        STRIDE,
        float(threshold),
        num_warps=4,
        num_stages=1,
    )
    _agreements[(grid, triton.cdiv(q, COLUMNS))](
        x,
        keys,
        scale,
        query,
        keep,
        gaps,
        norm,
        out,
        out,
        m,
        q,
        n,
        ROWS,
        COLUMNS,
        num_warps=4,
        num_stages=1,
    )
    return out, which
