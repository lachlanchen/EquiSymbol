"""CUDA reductions of the optical alphabet, with no dense page-by-alphabet tensor.

The block widths and maximum number of partial summaries are independent of
the number of classes. All tensors are allocated and owned by PyTorch.
Import lazily so the rest of the reader also works on CPU-only installations.
"""

import torch
import triton
import triton.language as tl

ROWS = 32
COLUMNS = 64
MAX_PARTS = 32
STRIDE = 132


@triton.jit(do_not_specialize=["M"])
def _blocks(
    X,
    K,
    V,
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
    value = tl.arange(0, 128)
    x = tl.load(X + row[:, None] * 256 + key[None, :], row[:, None] < M, 0.0)
    scale = tl.load(Scale).to(tl.float32)
    high = tl.full((R,), -float("inf"), tl.float32)
    winner = tl.full((R,), N, tl.int32)
    denom = tl.zeros((R,), tl.float32)
    sum_v = tl.zeros((R, 128), tl.float32)

    for block in range(group, tl.cdiv(N, C), P):
        col = block * C + tl.arange(0, C)
        k = tl.load(K + col[:, None] * 256 + key[None, :], col[:, None] < N, 0.0)
        v = tl.load(V + col[:, None] * 128 + value[None, :], col[:, None] < N, 0.0)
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
        sum_v = tl.dot(numerator.to(tl.float16), v, sum_v * adjust[:, None])
        high = new_high

    dst = Work + (row * P + group) * W
    tl.store(dst[:, None] + value[None, :], sum_v, row[:, None] < M)
    tl.store(dst + 128, high, row < M)
    tl.store(dst + 129, denom, row < M)
    tl.store(dst + 130, winner.to(tl.float32), row < M)


@triton.jit(do_not_specialize=["M"])
def _merge(
    Work,
    V,
    Slots,
    Gaps,
    Which,
    Mean,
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
    value = tl.arange(0, 128)
    src = Work + (i * P + part) * W
    peaks = tl.load(src + 128)
    sums = tl.load(src + 129)
    ids = tl.load(src + 130).to(tl.int32)
    high = tl.max(peaks, 0)
    index = tl.min(tl.where(peaks == high, ids, 2147483647), 0)
    factor = tl.exp(peaks - high)
    denom = tl.sum(factor * sums, 0)
    numerator = tl.load(src[:, None] + value[None, :])
    mean = tl.sum(numerator * factor[:, None], 0) / denom
    gap = tl.load(Gaps + i).to(tl.int1)
    confidence = tl.where(gap, 1.0, 1.0 / denom)
    which = tl.where(gap, 0, index)
    # The inactive sentinel guards an invalid input with a nonfinite score.
    # The Python caller checks all masses before returning a field.
    valid = (which >= 0) & (which < N) & (denom >= 1.0)
    slot = tl.load(Slots + which, valid, -1)
    chosen = ((slot > 0) & (confidence >= Threshold)) | gap
    tl.store(Which + i, which)
    tl.store(Mean + i * 128 + value, tl.where(gap, tl.load(V + value).to(tl.float32), mean))
    tl.store(Out + i, which.to(tl.float32))
    tl.store(Out + M + i, tl.where(chosen, slot, -1).to(tl.float32))
    tl.store(Out + 2 * M + i, tl.where(valid, confidence, float("nan")))
    tl.store(Normalizer + i, high)
    tl.store(Normalizer + M + i, denom)


@triton.jit(do_not_specialize=["M", "Q"])
def _agreements(
    X,
    K,
    Scale,
    Indices,
    Keep,
    Gaps,
    Normalizer,
    Summary,
    Out,
    M,
    Q,
    N: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
):
    # Recover only the coordinates occurring in the question. Repetitions
    # index one probability. They never change the normalization.
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.program_id(1) * C + tl.arange(0, C)
    key = tl.arange(0, 256)
    gap = tl.load(Gaps + row, row < M, 0).to(tl.int1)
    ix = tl.load(Indices + col, col < Q, 0)
    keep = tl.load(Keep + col, col < Q, 0).to(tl.int1) & (ix >= 0) & (ix < N)
    peak = tl.load(Normalizer + row, row < M, 0.0)
    denom = tl.load(Normalizer + M + row, row < M, 1.0)
    x = tl.load(X + row[:, None] * 256 + key[None, :], row[:, None] < M, 0.0)
    k = tl.load(K + ix[:, None] * 256 + key[None, :], keep[:, None], 0.0)
    z = tl.dot(x, tl.trans(k)).to(tl.float16).to(tl.float32) * tl.load(Scale)
    p = tl.exp(tl.minimum(z - peak[:, None], 0.0)) / denom[:, None]
    # Querying a winning class must reproduce the mass used for the decision.
    # A second half-precision contraction can round the very same dot differently.
    # Use the stored posterior entry, including the forced gap at class zero.
    winner = tl.load(Summary + row, row < M, -1.0).to(tl.int64)
    confidence = tl.load(Summary + 2 * M + row, row < M, 0.0)
    p = tl.where(gap[:, None], 0.0, p)
    p = tl.where(ix[None, :] == winner[:, None], confidence[:, None], p)
    p = tl.where(keep[None, :], p, 0.0)
    tl.store(Out + (col[None, :] + 3) * M + row[:, None], p, (row[:, None] < M) & (col[None, :] < Q))


def parts(classes: int) -> int:
    """Power of two groups, never more than one per real tile."""
    if not 1 <= classes <= (1 << 24):
        raise ValueError("Class indices must fit the transfer format")
    return min(MAX_PARTS, 1 << (triton.cdiv(classes, COLUMNS).bit_length() - 1))


def scratch(rows, classes):
    """Bytes of temporary tensors, excluding the inputs and returned tensors."""
    return 4 * rows * (parts(classes) * STRIDE + 2)


def contract(x, keys, values, scale, slots, gaps, query, keep, threshold):
    """Return the [mode, proposed slot, confidence, agreement...] rows, IDs and means."""
    m, n, q = len(x), len(keys), len(query)
    device = x.device
    groups = parts(n)
    if not (0 < m <= 32768 and 0 < q <= 960 and 0 <= threshold <= 1):
        raise ValueError("Invalid page, question or posterior threshold")
    for data, dtype, shape in (
        (x, torch.float16, (m, 256)),
        (keys, torch.float16, (n, 256)),
        (values, torch.float16, (n, 128)),
        (scale, torch.float32, ()),
        (slots, torch.int64, (n,)),
        (gaps, torch.bool, (m,)),
        (query, torch.int64, (q,)),
        (keep, torch.bool, (q,)),
    ):
        if (
            data.shape != shape
            or data.device != device
            or data.dtype != dtype
            or not data.is_contiguous()
        ):
            raise ValueError("Invalid optical tensor layout")
    work = torch.empty((m, groups, STRIDE), device=device, dtype=torch.float32)
    norm = torch.empty((2, m), device=device, dtype=torch.float32)
    which = torch.empty(m, device=device, dtype=torch.long)
    mean = torch.empty((m, 128), device=device, dtype=torch.float32)
    out = torch.empty((3 + q, m), device=device, dtype=torch.float32)
    grid = triton.cdiv(m, ROWS)
    _blocks[(groups, grid)](
        x, keys, values, scale, work, m, n, groups, ROWS, COLUMNS, STRIDE, num_warps=4, num_stages=1
    )
    _merge[(m,)](
        work,
        values,
        slots,
        gaps,
        which,
        mean,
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
    return out, which, mean
