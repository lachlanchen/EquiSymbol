"""Exact teacher-channel ranking and a directional upper bound on omission."""

import hashlib
import json
import os
from pathlib import Path
import resource
import time
from types import SimpleNamespace

import numpy as np
from safetensors import safe_open

from equisymbol import folded_writing as pen
from research.glyph_law.student import engine as st

PROTOCOL = "c21c28f6eee59ee9e9a83ab2152546dafee7d063e7a71e6ba57107288e51036a"
OUT = Path("evidence/stream-v1/folded-writing")
SEED = 602986


def norm_sq(row):
    """Squared norm times 2**298. All finite binary32 numbers are multiples of 2**-149."""
    result = 0
    for x in row.tolist():
        n, d = x.as_integer_ratio()
        # d = 2**(d.bit_length() - 1).
        result += (n * n) << (2 * (150 - d.bit_length()))
    return result


def exact(maps, n):
    """Stable sort, including any zero rows or ties, with no floating point operations."""
    all_masses = [norm_sq(a) * norm_sq(b) * norm_sq(c) for a, b, c in zip(*maps, strict=True)]
    order = sorted(range(len(all_masses)), key=lambda i: -all_masses[i])
    lower = all_masses[order[n]]
    upper = all_masses[order[n - 1]]
    return sorted(order[:n]), dict(
        count=len(order),
        zero=all_masses.count(0),
        boundary_tie=lower == upper,
        relative_gap=(1 - (lower / upper) ** 0.5) if upper else None,
        squared_times_two_pow_894=hashlib.sha256(
            "".join(f"{x}\n" for x in all_masses).encode()
        ).hexdigest(),
    )


def quadratic(maps, omitted):
    a, b, c = (v[omitted].astype(np.float64) for v in maps)
    na, nb, nc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
    active = (na * nb * nc) > 0
    pa = np.divide(nb * nc, na, out=np.zeros_like(na), where=active)
    pb = np.divide(na * nc, nb, out=np.zeros_like(nb), where=active)
    form = (a.T @ (pa[:, None] * a) + b.T @ (pb[:, None] * b)) / 2
    trace = float(np.sum(na * nb * nc))
    if not np.isfinite(form).all() or not np.isclose(np.trace(form), trace, rtol=4e-14, atol=0):
        raise ArithmeticError("Invalid quadratic form")
    return (a, b, c), (form + form.T) / 2, trace


def probe(maps, form, x):
    a, b, c = maps
    u, v = x @ a.T, x @ b.T
    contribution = ((u / (1 + np.exp(-u))) * v) @ c
    y = np.linalg.norm(contribution, axis=1)
    bounds = np.sum((x @ form) * x, axis=1)
    if not np.isfinite(y).all() or not np.isfinite(bounds).all():
        raise ArithmeticError("Nonfinite diagnostic")
    return dict(
        count=len(y),
        violations=int((y > bounds).sum()),
        largest_omission=float(y.max()),
        largest_form=float(bounds.max()),
        mean_omission=float(y.mean()),
        mean_form=float(bounds.mean()),
        worst_ratio=float(np.divide(y, bounds, where=bounds > 0, out=np.zeros_like(y)).max()),
    )


def check(file, j, prng):
    name = f"layers.{j}."
    gate = file.get_tensor(name + "gate.weight")
    finish = file.get_tensor(name + "finish.weight")
    layer = SimpleNamespace(gate=SimpleNamespace(weight=gate), finish=SimpleNamespace(weight=finish))
    selection = pen.channels(layer).tolist()
    a, b = np.split(gate.numpy(), 2)
    maps = (a, b, finish.numpy().T)
    assert all(x.shape == (1024, 384) and x.dtype == np.float32 and np.isfinite(x).all() for x in maps)
    winner, audit = exact(maps, 512)
    remove = np.delete(np.arange(1024), selection)
    part, matrix, t = quadratic(maps, remove)
    all_trace = quadratic(maps, slice(None))[2]
    baseline = quadratic(maps, slice(512, None))[2]
    values = np.linalg.eigvalsh(matrix)
    axes = probe(part, matrix, np.eye(384))
    x = prng.standard_normal((512, 384))
    directions = probe(part, matrix, x / np.linalg.norm(x, axis=1)[:, None])
    return dict(
        layer=j,
        ranking=audit,
        kept=selection,
        exact=(selection == winner),
        all_trace=all_trace,
        omitted=t,
        omitted_first_half_kept=baseline,
        omitted_fraction=t / all_trace,
        vs_first_half_kept=t / baseline,
        isotropic=t / 384,
        max_eigenvalue=float(values[-1]),
        min_eigenvalue=float(values[0]),
        max_eigenvalue_over_trace=float(values[-1]) / t,
        spectrum=[float(v) for v in values],
        axes=axes,
        directions=directions,
    )


def main():
    start = time.perf_counter()
    if len(os.sched_getaffinity(0)) != 1 or os.environ["CUDA_VISIBLE_DEVICES"] != "" or not __debug__:
        raise RuntimeError("Single CPU only")
    state = st.src.LOCAL / "shared/writer.safetensors"
    assert st.sha(OUT / "bounds.md") == PROTOCOL
    assert st.sha(state) == st.small.WEIGHTS and pen.START == (2, 5)
    g = np.random.Generator(np.random.PCG64(SEED))
    with safe_open(str(state), framework="pt", device="cpu") as f:
        rows = [check(f, j, g) for j in pen.START]
    valid = all(
        z["exact"] and not z["axes"]["violations"] and not z["directions"]["violations"] for z in rows
    )
    dest = OUT / "bounds.json"
    record = dict(
        schema="equisymbol/folded-omission/1",
        teacher=st.small.WEIGHTS,
        bindings={
            p: st.sha(p)
            for p in (
                "equisymbol/folded_writing.py",
                "radial/stream_visible_reply.py",
                "research/folded_writing/bounds.py",
                str(OUT / "bounds.md"),
            )
        },
        seed=SEED,
        reader_evaluations=0,
        all_verified=valid,
        layers=rows,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        measured_seconds_after_import=time.perf_counter() - start,
    )
    with dest.open("x") as f:
        json.dump(record, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(
        [
            (
                z["exact"],
                z["omitted_fraction"],
                z["vs_first_half_kept"],
                z["max_eigenvalue_over_trace"],
                z["ranking"]["relative_gap"],
            )
            for z in rows
        ],
        valid,
        st.sha(dest),
    )
    assert valid


if __name__ == "__main__":
    main()
