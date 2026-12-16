"""Fit the first visual decision. The interval scores and every writer stay frozen."""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch

from equisymbol import decide
from research.stream_legend import sha, read, write
from . import corpus as c

FOLDER = Path("models/glyph-stream/consult/")
WEIGHTS = FOLDER / "decision.f64"
FIT = c.PUBLIC / "fit.json"
CONTROL = c.LOCAL / "controls.f64"
EPS = 0.0001
RIDGE = 0.001
CODE = (
    "equisymbol/decide.py",
    "radial/stream_deictic.py",
    "radial/stream_spot.py",
    "equisymbol/library.py",
    str(c.PROGRAM / "fit.py"),
)
SIZES = dict(zip(decide.FEATURES, decide.DIMENSIONS, strict=True))


def balance(y):
    y = np.asarray(y)
    if y.ndim != 1 or not np.isin(y, [0, 1]).all() or len(set(y)) != 2:
        raise ValueError("Both roles required")
    n = y.sum()
    return np.where(y != 0, 0.5 / n, 0.5 / (len(y) - n))


def objective(b, x, y, mass):
    w = b[:-1]
    z = x @ w + b[-1]
    loss = np.logaddexp(0, np.where(y != 0, -z, z))
    residual = (expit(z) - y) * mass
    derivative = x.T @ residual + RIDGE * w
    return float(loss @ mass + 0.5 * RIDGE * (w @ w)), np.r_[derivative, residual.sum()]


def linear(x, b):
    return x @ b[:-1] + b[-1]


def fit(features, y):
    x = np.asarray(features, dtype=np.float64)
    mass = balance(y)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or len(x) != len(y) or not np.isfinite(x).all():
        raise ValueError("Bad features")
    average = x.mean(axis=0)
    scale = np.maximum(EPS, x.std(axis=0))
    z = (x - average) / scale
    t = perf_counter()
    out = minimize(
        objective,
        np.zeros(x.shape[1] + 1),
        method="L-BFGS-B",
        jac=True,
        args=(z, y, mass),
        options=dict(maxiter=500, gtol=1e-9, ftol=1e-14, maxls=50),
    )
    score, grad = objective(out.x, z, y, mass)
    if not out.success or not np.isfinite(score) or not np.max(abs(grad)) < 1e-6:
        raise ArithmeticError(f"Did not converge: {out.message} {out.nit} {np.max(abs(grad))}")
    w = out.x[:-1] / scale
    folded = np.r_[w, out.x[-1] - average @ w]
    logits = linear(x, folded)
    delta = float(np.max(np.abs(logits - linear(z, out.x))))
    if delta > 1e-9:
        raise ArithmeticError("Centring did not fold")
    counts = Counter((int(t), int(a > 0)) for t, a in zip(y, logits, strict=True))
    return folded, dict(
        loss=float(score),
        max_gradient=float(np.max(abs(grad))),
        steps=int(out.nit),
        parameters=int(folded.size),
        max_fold_error=delta,
        seconds=perf_counter() - t,
        confusion=[[counts[k, j] for j in range(2)] for k in range(2)],
    )


@torch.inference_mode()
def extract(reader, pages, *, check=True):
    """Sort a bounded group by length, then restore the original order."""
    n = len(pages)
    if not n:
        raise ValueError("Empty extraction")
    data = {k: np.empty((n, d), np.float64) for k, d in SIZES.items()}
    order = sorted(range(n), key=lambda j: len(pages[j]))
    picture = lru_cache(maxsize=65536)(decide.picture)

    def run(batch):
        pic, lens = decide.pixels(batch, reader.device, cell=picture)
        return decide.observe(reader, pic, lens).summaries(controls=True)

    for start in range(0, n, 32):
        js = order[start : start + 32]
        batch = [pages[j] for j in js]
        for k, v in zip(SIZES, run(batch), strict=True):
            data[k][js] = v.cpu().numpy()
    # Reverse a fixed screen of real queries before the fit. Tests the
    # orderless features without forcing a prediction change in context.
    n_reverse = min(128, n) if check else 0
    worst = 0.0
    for s in range(0, n_reverse, 32):
        js = order[s : min(s + 32, n_reverse)]
        batch = [decide.Folio(pages[j].cells[::-1]) for j in js]
        b = run(batch)[1].cpu().numpy()
        worst = max(worst, float(np.max(np.abs(b - data["bag"][js]))))
    if worst > 1e-9:
        raise ArithmeticError("Orderless control changed")
    return data, dict(reversals=n_reverse, bag_error=worst, pictures=picture.cache_info().misses)


def pinned(pin):
    if not __debug__ or sha(FIT) != pin:
        raise ValueError("Need the external fit digest")
    frame = read(FIT)
    assert frame["code"] == {f: sha(f) for f in CODE}
    assert frame["protocol"] == sha(c.PUBLIC / "protocol.md") == c.PROTOCOL
    assert frame["pointer"] == sha(decide.HERE / "subject.safetensors") == decide.POINTER
    assert frame["corpus"] == sha(c.CORPUS)
    assert frame["weights"] == sha(WEIGHTS) and frame["controls"] == sha(CONTROL)
    w = np.fromfile(CONTROL, dtype="<f8")
    assert w.shape == (SIZES["length"] + SIZES["bag"] + 2,)
    length, bag = np.split(w, [SIZES["length"] + 1])
    h = np.fromfile(WEIGHTS, dtype="<f8")
    assert h.shape == (SIZES["context"] + 1,)
    return frame, dict(length=length, bag=bag, context=h)


def main(panel):
    from research.glyph_law.inputs import bounds, receipt
    from research.stream_written_cases import Sources

    start = perf_counter()
    cg = bounds(8, False)
    for f in (FIT, WEIGHTS, CONTROL):
        if f.exists():
            raise FileExistsError(f)
    inputs = Sources()
    reader = decide.load_reader()
    batch = []
    roles = []
    for row, q in c.roster(panel, "fit", inputs):
        batch.append(q)
        roles.append(row["role"])
    y = np.array(roles, np.int32)
    print("fit views", len(y), int(y.sum()), flush=True)
    then = perf_counter()
    x, counts = extract(reader, batch)
    counts["seconds"] = perf_counter() - then
    print("extracted", counts, flush=True)
    stats = {}
    weights = {}
    for name in SIZES:
        weights[name], stats[name] = fit(x[name], y)
        print("fit", name, stats[name], flush=True)
    diffs = []
    decision = decide.Gate(reader, weights["context"])
    for i in range(min(len(y), 64)):
        single = decision.decide(batch[i])
        z = linear(x["context"][i], weights["context"])
        diffs.append([float(abs(single.score - z)), bool((z > 0) != (single.request is not None))])
    counts.update(
        first=len(diffs),
        different=sum(d[1] for d in diffs),
        max_single_score_error=max(d[0] for d in diffs),
    )
    FOLDER.mkdir(parents=True, exist_ok=True)
    weights["context"].astype("<f8").tofile(WEIGHTS)
    np.r_[weights["length"], weights["bag"]].astype("<f8").tofile(CONTROL)
    gate = decide.Gate.load(WEIGHTS, sha(WEIGHTS), reader=reader)
    assert torch.equal(gate.weights, decision.weights)
    cost = receipt(cg, start)
    assert cost["swap_bytes"] == 0 and cost["seconds"] < 5400
    write(
        FIT,
        dict(
            protocol=c.PROTOCOL,
            corpus=panel,
            pointer=decide.POINTER,
            weights=sha(WEIGHTS),
            controls=sha(CONTROL),
            weight_bytes=WEIGHTS.stat().st_size,
            code={f: sha(f) for f in CODE},
            features=counts,
            fit=stats,
            rows=len(y),
            frozen=sum(p.numel() for p in reader.net.parameters()),
            cost=cost,
        ),
    )
    pinned(sha(FIT))
    print("terminal", sha(FIT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
