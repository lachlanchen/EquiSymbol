"""Check gap, collision and tie behavior without a CUDA device or packaged weights."""

import os

if os.environ.get("TRITON_INTERPRET") != "1":
    raise SystemExit("Use TRITON_INTERPRET=1 to exercise these kernels on a CPU")
import torch as t
from equisymbol.focused_tiles import _blocks, _merge, _agreements, parts, STRIDE
from equisymbol.alphabet_attention import sequential
from equisymbol import alphabet_tiles as original

t.manual_seed(197)
for m, n, q in [(3, 5, 6), (45, 395, 8), (63, 119, 57), (33, 2399, 52)]:
    z = t.randn(m, 256).half()
    keys = t.randn(n, 256).half()
    keys[-1] = keys[0]
    z[0] = keys[-1]
    vals = t.randn(n, 128).half()
    groups = parts(n)
    scale = t.tensor(0.061)
    slots = t.arange(n).long()
    gaps = t.arange(m) % 5 == 1
    query = t.arange(q) % n
    keep = t.arange(q) % 5 != 3
    out = t.empty(3 + q, m)
    norm = t.empty(2, m)
    which = t.empty(m, dtype=t.long)
    work = t.empty(m, groups, STRIDE)
    grid = (m + 31) // 32
    _blocks[(groups, grid)](z, keys, scale, work, m, n, groups, 32, 64, STRIDE)
    _merge[(m,)](work, slots, gaps, which, out, norm, m, n, groups, STRIDE, 0.1)
    _agreements[(grid, 1)](z, keys, scale, query, keep, gaps, norm, out, out, m, q, n, 32, 64)
    x, y, _ = sequential(z, keys, vals, scale, slots, gaps, query, keep, 0.1)
    assert (y == which).all() and which[0].item() == 0
    assert bool((out[3:][~keep] == 0).all())
    # Reference for the GPU change is the earlier tile algorithm. A CPU
    # half GEMM can round differently. Report that separate discrepancy too.
    old = t.empty_like(out)
    denom = t.empty_like(norm)
    mode = t.empty_like(which)
    value = t.empty(m, 128)
    scratch = t.empty(m, groups, original.STRIDE)
    original._blocks[(groups, grid)](
        z, keys, vals, scale, scratch, m, n, groups, 32, 64, original.STRIDE
    )
    original._merge[(m,)](
        scratch, vals, slots, gaps, mode, value, old, denom, m, n, groups, original.STRIDE, 0.1
    )
    original._agreements[(grid, 1)](z, keys, scale, query, keep, gaps, denom, old, old, m, q, n, 32, 64)
    print(
        m,
        n,
        "cpu_versus_tiles",
        float((x - out).abs().max()),
        "old_versus_new",
        float((old - out).abs().max()),
    )
    assert t.isfinite(x).all() and t.equal(mode, which)
    t.testing.assert_close(old, out, atol=0.00001, rtol=0)
    t.testing.assert_close(denom, norm, atol=0.00001, rtol=0)
