"""Learn cross-view targets after removing each within-field shape mean."""

from __future__ import annotations

import sys
from time import perf_counter

import numpy as np
import torch

from research.stream_foreign_features import resources
from research.stream_runtime import job
from research.stream_legend import sha, read, write
from research.glyph_law.inputs import bounds
from research.pooled_reader import teacher
from research.train_stream_corpus import energy
from . import addresses as ad, tower


REPORT = ad.PUBLIC / "agreement.json"
PRIVATE = ad.PRIVATE / "agreement"
CACHE = PRIVATE / "codes"
BASIS = PRIVATE / "basis.npz"
N = 32
SCALE = 24
RIDGE = 0.001
SPLIT = tower.DIM
TOTAL = tower.DIM + teacher.DIM
FILES = (
    *tower.FILES,
    "research/glyph_context/correlation.py",
    "research/pooled_reader/teacher.py",
)


def center(tensor, index, live=None):
    """Orthogonal removal of the within-group intercepts along each row.

    Each sample has its own group numbering. Inactive positions make no
    contribution, even if their numeric address is also used by valid glyphs.
    """
    if tensor.ndim != 3 or tensor.shape[:2] != index.shape:
        raise ValueError("Bad group matrix")
    x = tensor
    if live is None:
        live = torch.ones_like(index, dtype=torch.bool)
    torch._assert_async(((index >= 0) & (index < x.size(1))).all(), "Broken group address")
    x = x.masked_fill(~live[..., None], 0)
    ids = index.long()
    count = torch.zeros_like(index, dtype=x.dtype).scatter_add_(1, ids, live.to(x.dtype)).gather(1, ids)
    loc = ids[..., None].expand_as(x)
    sums = torch.zeros_like(x).scatter_add_(1, loc, x).gather(1, loc)
    eligible = (count > 1) & live
    delta = x - sums / count.clamp_min(1)[..., None]
    return delta.masked_fill(~eligible[..., None], 0), eligible


def whitener(a, ridge=RIDGE):
    lam = ridge * np.trace(a) / len(a)
    if lam <= 0 or not np.isfinite(lam):
        raise ValueError("Degenerate teacher")
    values, dirs = np.linalg.eigh(a)
    if values.min() < -0.1 * lam:
        raise ValueError("Covariance cannot have a negative direction")
    return (dirs / np.sqrt(values + lam)) @ dirs.T, lam


def standardize(w, cov):
    scale = np.sqrt(np.einsum("ij,ij->j", w, cov @ w))
    if not np.all(scale > 1e-12):
        raise ValueError("Null teaching direction")
    return w / scale


def fit(cov, split=SPLIT, n=N):
    if not 1 <= n <= min(split, len(cov) - split) or cov.dtype != np.float64:
        raise ValueError("Incompatible view widths")
    if not np.allclose(cov, cov.T, atol=1e-9, rtol=1e-12):
        raise ValueError("Nonsymmetric moments")
    cov = 0.5 * (cov + cov.T)
    vv = cov[:split, :split]
    ll = cov[split:, split:]
    vl = cov[:split, split:]
    wx, a = whitener(vv)
    wy, b = whitener(ll)
    u, s, vt = np.linalg.svd(wx @ vl @ wy, full_matrices=False)
    if s.max() > 1 + 1.0e-9 or not np.isfinite(s).all():
        raise ArithmeticError("Impossible regularized canonical correlations")
    left = wx @ u[:, :n]
    right = wy @ vt.T[:, :n]
    assert np.allclose(left.T @ (vv + a * np.eye(len(vv))) @ left, np.eye(n), atol=1e-8)
    assert np.allclose(right.T @ (ll + b * np.eye(len(ll))) @ right, np.eye(n), atol=1e-8)
    assert np.allclose(left.T @ vl @ right, np.diag(s[:n]), atol=1e-8)
    both = standardize(np.concatenate([left, right], axis=0), cov)
    _, principal = np.linalg.eigh(ll)
    text = standardize(principal[:, ::-1][:, :n], ll)
    return dict(
        visual=left,
        language=right,
        shared=both,
        text=text,
        canonical=s[:n],
        ridge=np.array([a, b]),
        covariance=cov,
    )


def correlation(basis, cov):
    a, b = basis["visual"], basis["language"]
    k = len(a)
    x = (a.T @ cov[:k, :k] @ a).diagonal()
    y = (b.T @ cov[k:, k:] @ b).diagonal()
    xy = (a.T @ cov[:k, k:] @ b).diagonal()
    if np.any(x <= 0) or np.any(y <= 0):
        raise ValueError("Constant channel in evaluation")
    v = xy / np.sqrt(x * y)
    assert np.isfinite(v).all() and np.max(np.abs(v)) < 1 + 1e-8
    return dict(mean=float(v.mean()), minimum=float(v.min()), each=v.tolist())


def parts(rows, ordinals, groups, rotated, hold, device):
    """Contiguous packing for runs of complete rows, with no storage padding."""
    for i in range(0, len(rows), 128):
        r = rows[i : i + 128]
        start = int(r[0]["first"])
        end = int(r[-1]["first"]) + int(r[-1]["total"])
        assert end - start == r["total"].sum()
        sl = slice(start, end)
        first = np.repeat(r["first"].astype("i8") - start, r["total"].astype("i8"))
        group = first + groups[sl]
        swap = first + rotated[sl]
        assert np.array_equal(group[swap], group)
        reserved = np.repeat(hold[i : i + len(r)], r["total"].astype("i8"))
        yield (
            sl,
            tuple(
                torch.as_tensor(v, device=device)
                for v in (group, swap, reserved.astype(bool), ordinals[sl].copy())
            ),
        )


def features(keys, visual, language, sl):
    group, swap, held, at = keys
    x = visual[sl].float()
    y = language[at.long()].float()
    # Each signed-byte sum of at most 960 terms is an exactly representable integer.
    z = torch.cat([x, y], -1)
    delta, repeated = center(z[None], group[None])
    return delta[0], repeated[0], swap, held


def scatter(frames, vision, language, device):
    # Accumulate moments for the observed pairing and the rotated text control.
    data = torch.zeros(3, TOTAL, TOTAL, dtype=torch.float64, device=device)
    count = torch.zeros(2, dtype=torch.int64, device=device)
    for j, (section, ids) in enumerate(frames(), 1):
        delta, good, permutation, held = features(ids, vision, language, section)
        x = delta.double()
        a = x.masked_fill(held[:, None], 0)
        b = x.masked_fill(~held[:, None], 0)
        c = torch.cat([b[:, :SPLIT], b.index_select(0, permutation)[:, SPLIT:]], 1)
        for k, matrix in enumerate((a, b, c)):
            data[k].addmm_(matrix.T, matrix)
        count += torch.stack([(good & ~held).sum(), (good & held).sum()])
        if j % 160 == 0:
            print("scatter", section.stop, flush=True)
    fit_count, check_count = map(int, count.tolist())
    if min(fit_count, check_count) <= 0:
        raise ArithmeticError("No repeated glyphs")
    train, validation, control = data.cpu().numpy()
    basis = fit(train / fit_count)
    measures = dict(
        fit=correlation(basis, train / fit_count),
        excluded=correlation(basis, validation / check_count),
        control=correlation(basis, control / check_count),
        canonical=basis["canonical"].tolist(),
        regularization=basis["ridge"].tolist(),
        repeated=fit_count,
        excluded_repeated=check_count,
    )
    return basis, measures


def encode(frames, vision, language, basis, n, device):
    cache = np.memmap(CACHE, "i1", "w+", shape=(n, 2 * N))
    weights = torch.as_tensor(basis["shared"], device=device)
    single = torch.as_tensor(basis["text"].copy(), device=device)
    stats = torch.zeros((2, 3), device=device, dtype=torch.float64)
    total = 0
    for j, (section, ids) in enumerate(frames(), 1):
        delta, good, _, _ = features(ids, vision, language, section)
        batch = delta.double()
        values = torch.stack([batch @ weights, batch[:, SPLIT:] @ single], 1)
        fixed = (values * SCALE).round()
        quant = fixed.clamp(-127, 127).to(torch.int8)
        err = (quant.double() / SCALE - values).square()
        stats += torch.stack(
            [values.square().sum((0, 2)), err.sum((0, 2)), (fixed.abs() > 127).sum((0, 2))], 1
        )
        torch._assert_async(
            (quant.masked_fill(good[:, None, None], 0) == 0).all(), "Singleton invented a difference"
        )
        cache[section] = quant.view(-1, 2 * N).cpu().numpy()
        total += len(delta)
        if j % 160 == 0:
            print("quantize", section.stop, flush=True)
    assert total == n
    cache.flush()
    del cache
    result = {}
    for (norm, noise, count), name in zip(stats.tolist(), ("shared", "text"), strict=True):
        assert norm > 0 and 0 <= noise <= norm
        result[name] = dict(energy=norm, clipped=int(count), relative_square_error=noise / norm)
    return result


def bindings(visual, language):
    return dict(
        protocol=ad.PROTOCOL,
        method=ad.METHOD,
        positions=tower.FIRST,
        visual=visual,
        text=language,
        alignment=ad.INDEX,
        width=N,
        ridge=RIDGE,
        scale=SCALE,
        torch=str(torch.__version__),
        numpy=np.__version__,
        code={f: sha(f) for f in FILES},
    )


def authenticated(pin):
    if not pin or sha(REPORT) != pin:
        raise ValueError("Missing external correlation digest")
    r = read(REPORT)
    b = r["bindings"]
    assert b == bindings(b["visual"], b["text"])
    assert sha(tower.REPORT) == b["visual"] and sha(teacher.REPORT) == b["text"]
    assert sha(CACHE) == r["codes"] and sha(BASIS) == r["basis"]
    assert CACHE.stat().st_size == 2 * r["positions"] * N and sha(ad.REPORT) == tower.FIRST
    return r


def transfer(path, size, device):
    codes = np.memmap(path, "i1", "r", shape=size)
    assert path.stat().st_size == codes.nbytes
    target = torch.empty(size, device=device, dtype=torch.int8)
    for i in range(0, len(codes), 262144):
        target[i : i + 262144].copy_(torch.from_numpy(codes[i : i + 262144].copy()))
    return target


@torch.inference_mode()
def main(visual, text):
    if REPORT.exists() or PRIVATE.exists():
        raise FileExistsError("Preserve previous agreement")
    bounds(20, True)
    start = perf_counter()
    record = ad.certified(tower.FIRST)
    vision = tower.authenticated(visual)
    lang = teacher.certify(text, ad.INDEX)
    _, rows = ad.index.certify(ad.INDEX)
    _, _, groups, swapped, hold = ad.inputs(record)
    ordinal = np.memmap(ad.index.DIRECTORY / "endings", "<i4", "r")
    n = record["positions"]
    assert n == vision["positions"] == len(ordinal)
    PRIVATE.mkdir(parents=True, exist_ok=False)
    with job(0.78) as run:
        assert run.world == 1
        torch.set_float32_matmul_precision("highest")
        before = energy(run.gpus)

        def frames():
            return parts(rows, ordinal, groups, swapped, hold, run.device)

        patches = transfer(tower.CACHE, (n, tower.DIM), run.device)
        codes = transfer(teacher.FILE, (lang["tokens"], teacher.DIM), run.device)
        basis, report = scatter(frames, patches, codes, run.device)
        assert report["repeated"] + report["excluded_repeated"] == sum(
            z["repeated"] for z in record["groups"].values()
        )
        assert report["excluded_repeated"] == sum(
            z["repeated_validation"] for z in record["groups"].values()
        )
        np.savez(BASIS, **basis)
        stats = encode(frames, patches, codes, basis, n, run.device)
        torch.cuda.synchronize()
        after = energy(run.gpus)
        digest = sha(CACHE)
        cost = resources(start)
        assert not cost["swap"] and cost["wall_seconds"] < 3600 and cost["allocated"] <= 19 * 2**30
        assert cost["cgroup_peak"] <= 20 * 2**30
        write(
            REPORT,
            dict(
                bindings=bindings(visual, text),
                positions=n,
                basis=sha(BASIS),
                codes=digest,
                **report,
                quantized=stats,
                board_before=before,
                board_after=after,
                cost=cost,
            ),
        )
        print(
            "agreement terminal",
            report["excluded"]["mean"],
            report["control"]["mean"],
            sha(REPORT),
            flush=True,
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
