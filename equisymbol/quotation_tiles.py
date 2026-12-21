"""Optical probabilities for quotation without accumulating a vector mean.

Keep the existing half-dot, peak convention, block order and agreement law.
This specialization need only store three scalars for each partial sum.
"""

import torch
import triton
import triton.language as tl

from .alphabet_tiles import ROWS, COLUMNS, parts, _agreements


@triton.jit(do_not_specialize=["M"])
def _partition(
    X,
    K,
    Scale,
    Work,
    M,
    N: tl.constexpr,
    P: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
):
    part = tl.program_id(0)
    row = tl.program_id(1) * R + tl.arange(0, R)
    key = tl.arange(0, 256)
    x = tl.load(X + row[:, None] * 256 + key[None, :], row[:, None] < M, 0.0)
    scale = tl.load(Scale).to(tl.float32)
    high = tl.full((R,), -float("inf"), tl.float32)
    winner = tl.full((R,), N, tl.int32)
    denom = tl.zeros((R,), tl.float32)
    for tile in range(part, tl.cdiv(N, C), P):
        col = tile * C + tl.arange(0, C)
        k = tl.load(K + col[:, None] * 256 + key[None, :], col[:, None] < N, 0.0)
        z = tl.dot(x, tl.trans(k)).to(tl.float16).to(tl.float32) * scale
        z = tl.where(col[None, :] < N, z, -float("inf"))
        peak = tl.max(z, 1)
        index = tl.min(tl.where(z == peak[:, None], col[None, :], N), 1)
        better = (peak > high) | ((peak == high) & (index < winner))
        winner = tl.where(better, index, winner)
        top = tl.maximum(high, peak)
        denom = denom * tl.exp(high - top) + tl.sum(tl.exp(z - top[:, None]), 1)
        high = top
    addr = Work + (row * P + part)
    tl.store(addr, high, row < M)
    tl.store(addr + M * P, denom, row < M)
    tl.store(addr + 2 * M * P, winner.to(tl.float32), row < M)


@triton.jit(do_not_specialize=["M"])
def _combine(
    Work,
    Slots,
    Gaps,
    Which,
    Out,
    Norm,
    M,
    N: tl.constexpr,
    P: tl.constexpr,
    Threshold: tl.constexpr,
):
    i = tl.program_id(0)
    src = Work + i * P + tl.arange(0, P)
    peaks = tl.load(src)
    sums = tl.load(src + M * P)
    ids = tl.load(src + 2 * M * P).to(tl.int32)
    high = tl.max(peaks, 0)
    best = tl.min(tl.where(peaks == high, ids, 2147483647), 0)
    denom = tl.sum(tl.exp(peaks - high) * sums, 0)
    gap = tl.load(Gaps + i).to(tl.int1)
    conf = tl.where(gap, 1.0, 1.0 / denom)
    which = tl.where(gap, 0, best)
    valid = (which >= 0) & (which < N) & (denom >= 1.0)
    slot = tl.load(Slots + which, valid, -1)
    chosen = ((slot > 0) & (conf >= Threshold)) | gap
    tl.store(Which + i, which)
    tl.store(Out + i, which.to(tl.float32))
    tl.store(Out + M + i, tl.where(chosen, slot, -1).to(tl.float32))
    tl.store(Out + 2 * M + i, tl.where(valid, conf, float("nan")))
    tl.store(Norm + i, high)
    tl.store(Norm + M + i, denom)


def scratch(rows, classes):
    return 4 * rows * (3 * parts(classes) + 2)


def contract(x, keys, values, scale, slots, gaps, query, keep, threshold):
    """Same signature as alphabet_tiles.contract. No consumer of its mean here."""
    m, n, q = len(x), len(keys), len(query)
    dev = x.device
    p = parts(n)
    if dev.type != "cuda" or not (
        0 < m <= 32768 and 0 < q <= 960 and 0 <= threshold <= 1
    ):
        raise ValueError("Expected bounded camera and question sizes on CUDA")
    for a, dims, tp in (
        (x, (m, 256), torch.float16),
        (keys, (n, 256), torch.float16),
        (gaps, (m,), torch.bool),
        (scale, (), torch.float32),
        (slots, (n,), torch.int64),
        (query, (q,), torch.int64),
        (keep, (q,), torch.bool),
    ):
        if not (
            a.shape == dims and a.device == dev and a.is_contiguous() and a.dtype == tp
        ):
            raise ValueError("Invalid optical tensor")
    temp = torch.empty((3, m, p), device=dev, dtype=torch.float32)
    summary = torch.empty((2, m), device=dev, dtype=torch.float32)
    which = torch.empty(m, device=dev, dtype=torch.long)
    out = torch.empty((3 + q, m), device=dev, dtype=torch.float32)
    grid = triton.cdiv(m, ROWS)
    _partition[(p, grid)](
        x, keys, scale, temp, m, n, p, ROWS, COLUMNS, num_warps=4, num_stages=1
    )
    _combine[(m,)](
        temp,
        slots,
        gaps,
        which,
        out,
        summary,
        m,
        n,
        p,
        float(threshold),
        num_warps=1,
        num_stages=1,
    )
    _agreements[(grid, triton.cdiv(q, COLUMNS))](
        x,
        keys,
        scale,
        query,
        keep,
        gaps,
        summary,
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
    # Empty trailing axis preserves the shared concatenation path on long pages.
    return out, which, out.new_empty((m, 0))
