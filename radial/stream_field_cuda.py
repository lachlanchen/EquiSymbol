"""Optional exact physical selection for a trained 2048-row allocation on CUDA.

One program owns a complete incoming row. The 2048 lanes carry partial maxima
and their ties through the 48,348 addresses. An optional early exit compares
the best direct score with a strict bound on every shared address. Neither
route writes the matrix of expanded scores to device memory.
"""

import torch
import triton
import triton.language as tl
from .stream_field_search import BASE, SIZE, Result

OWN = 2048


@triton.jit
def _plus(a, b):
    # PTX instruction with explicit round-to-nearest and no denormal flush.
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        dtype=tl.float32,
        is_pure=True,
        pack=1,
        args=[a, b],
    )


@triton.jit
def _four(a, b, c, d):
    return _plus(_plus(_plus(a, b), c), d)


@triton.jit
def _mode(
    Scores,
    Places,
    Fixed,
    Report,
    Certificate,
    N: tl.constexpr,
    P: tl.constexpr,
    L: tl.constexpr,
    EARLY: tl.constexpr,
):
    row = tl.program_id(0)
    x = Scores + row * (L + 4 * P)
    u = tl.arange(0, L)
    winner = tl.load(Places + u)
    val = tl.load(x + 4 * P + u)
    n = tl.full((L,), 1, tl.int32)
    # Reject nonfinite inputs or a coordinate that could overflow the sum.
    g = tl.arange(0, 256)
    a = tl.load(x + g, mask=g < P, other=0.0)
    b = tl.load(x + P + g, mask=g < P, other=0.0)
    c = tl.load(x + 2 * P + g, mask=g < P, other=0.0)
    d = tl.load(x + 3 * P + g, mask=g < P, other=0.0)
    safe = 4.2535293329816107e37
    ok = (tl.abs(a) <= safe) & (tl.abs(b) <= safe) & (tl.abs(c) <= safe) & (tl.abs(d) <= safe)
    good = (tl.min(ok.to(tl.int32), 0) == 1) & (
        tl.min((tl.abs(val) < float("inf")).to(tl.int32), 0) == 1
    )
    if EARLY:
        m0 = tl.max(tl.where(g < P, a, -float("inf")), 0)
        m1 = tl.max(tl.where(g < P, b, -float("inf")), 0)
        m2 = tl.max(tl.where(g < P, c, -float("inf")), 0)
        m3 = tl.max(tl.where(g < P, d, -float("inf")), 0)
        bound = _four(m0, m1, m2, m3)
        skip = tl.max(val, 0) > bound
    else:
        bound = tl.full((), -float("inf"), tl.float32)
        skip = tl.full((), 0, tl.int1)
    if not skip:
        for j in tl.range(0, N, L, num_stages=1):
            addr = j + u
            include = tl.load(Fixed + addr, mask=addr < N, other=1) == 0
            i0 = addr // P
            i1 = addr % P
            t0 = tl.load(x + i0, mask=include, other=0.0)
            t1 = tl.load(x + P + i1, mask=include, other=0.0)
            t2 = tl.load(x + 2 * P + (i0 + i1) % P, mask=include, other=0.0)
            t3 = tl.load(x + 3 * P + (i0 + 2 * i1) % P, mask=include, other=0.0)
            s = _four(t0, t1, t2, t3)
            replace = include & (s > val)
            same = include & (s == val)
            n = tl.where(replace, 1, n + same.to(tl.int32))
            update = replace | (same & (addr < winner))
            winner = tl.where(update, addr, winner)
            val = tl.where(update, s, val)
    maximum = tl.max(val, 0)
    ties = tl.sum(tl.where(val == maximum, n, 0), 0)
    first = tl.min(tl.where(val == maximum, winner, N), 0)
    tl.store(Report + row * 4, tl.where(good, first, -1))
    tl.store(Report + row * 4 + 1, tl.where(good, ties, 0))
    tl.store(Report + row * 4 + 2, tl.where(skip, L, N))
    tl.store(Report + row * 4 + 3, tl.where(skip, 0, P))
    tl.store(Certificate + row * 2, maximum)
    tl.store(Certificate + row * 2 + 1, tl.where(skip, bound, -float("inf")))


class CudaSearch:
    """Restore the two small integer maps once, separate from stream timing.

    The accelerator marks any illegal row with a negative address and zero
    winners. The user-level gather uses index_select and cannot wrap a negative
    address to the last image. Use require() when reading a result directly.
    """

    def __init__(self, assigned: torch.Tensor):
        if (
            assigned.device.type != "cuda"
            or assigned.ndim != 1
            or assigned.numel() != OWN
            or assigned.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Require 2048 direct addresses on one GPU")
        indices = assigned.tolist()
        if len(set(indices)) != OWN or min(indices) < 0 or max(indices) >= SIZE:
            raise ValueError("Direct output addresses must be distinct and legal")
        self.device = assigned.device
        self.places = torch.tensor(indices, dtype=torch.int32, device=self.device)
        self.fixed = torch.zeros(SIZE, dtype=torch.uint8, device=self.device)
        self.fixed.index_fill_(0, self.places.long(), 1)

    def __call__(self, scores: torch.Tensor, early=True) -> Result:
        if not (
            scores.device == self.device
            and scores.ndim == 2
            and scores.shape[1] == 4 * BASE + OWN
            and scores.dtype == torch.float32
            and scores.is_contiguous()
            and not scores.is_neg()
            and 1 <= len(scores) <= 524288
            and isinstance(early, bool)
        ):
            raise ValueError("Require contiguous binary32 scores on the original GPU")
        result = torch.empty((len(scores), 4), dtype=torch.int32, device=self.device)
        tops = torch.empty((len(scores), 2), dtype=torch.float32, device=self.device)
        with torch.cuda.device(self.device):
            _mode[(len(scores),)](
                scores, self.places, self.fixed, result, tops, SIZE, BASE, OWN, early, num_warps=4
            )
        return Result(result, tops)


def require(result: Result):
    if bool((result.selection[:, 0] < 0).any()):
        raise ValueError("Nonfinite or excessive scores")
    return result
