"""Fit one shared visual readout. No images or annotations from evaluation."""

import os
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize

from equisymbol.article_scale import WIDTH
from equisymbol.visual_support import SCALARS
from research.one_field import common as c
from research.stream_legend import read, sha, write

from . import collect as data, sources as r
from .optimum import Objective

OUT = r.PUBLIC / "fit.json"
VECTOR = r.HOME / "scale.f64"


def bindings(pin):
    x = data.frozen(pin)
    assert x["width"] == WIDTH and x["questions"] >= 5000
    return dict(
        data=pin,
        pages=x["bindings"]["pages"],
        model=x["bindings"]["model"],
        rule=r.RULE,
        solver=sha(Path(__file__)),
        theory=sha(r.PUBLIC / "theory.json"),
        objective=sha(Path(__file__).with_name("optimum.py")),
    )


def load(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Require the terminal readout")
    result = read(OUT)
    assert result["bindings"] == bindings(result["bindings"]["data"])
    assert sha(VECTOR) == result["weights"] and result["gradient_max"] < 1e-4
    return result, np.fromfile(VECTOR, "<f8").reshape(WIDTH)


def solve(x, meta):
    # Never allocate a second feature matrix in double precision.
    div = x[:, -SCALARS:].std(axis=0).clip(min=0.01)
    x[:, -SCALARS:] /= div
    loss = Objective(x, meta["starts"], np.log(meta["density"]), meta["labels"])
    origin = np.zeros(WIDTH, dtype=np.float64)
    initial, grad = loss(origin)
    trace = []

    latest = {}

    def evaluate(z):
        value, delta = loss(z)
        latest.update(z=z.copy(), cost=value, grad=delta.copy())
        return value, delta

    def report(z):
        if np.array_equal(latest["z"], z):
            value, delta = latest["cost"], latest["grad"]
        else:
            value, delta = evaluate(z)
        trace.append([float(value), float(abs(delta).max())])
        print("pass", len(trace), *trace[-1], flush=True)

    fit = minimize(
        evaluate,
        origin,
        jac=True,
        method="L-BFGS-B",
        options=dict(gtol=1e-7, ftol=1e-14, maxiter=200, maxcor=20),
        callback=report,
    )
    value, gradient = loss(fit.x)
    w = fit.x.copy()
    w[-SCALARS:] /= div
    record = dict(
        iterations=int(fit.nit),
        evals=int(fit.nfev),
        solver_message=str(fit.message),
        solver_success=bool(fit.success),
        initial=float(initial),
        initial_gradient=float(abs(grad).max()),
        scale=div.tolist(),
        objective=float(value),
        unpenalized=float(value - 0.005 * (fit.x @ fit.x)),
        trace=trace,
        gradient_max=float(abs(gradient).max()),
        gradient_l2=float(np.linalg.norm(gradient)),
        residual_estimate=float(50 * (gradient @ gradient)),
        norm=float(np.linalg.norm(fit.x)),
    )
    return w, record


def main(pin):
    cg, t = c.setup([OUT, VECTOR], cpu=True)
    b = bindings(pin)
    info = read(data.OUT)
    shape = info["fields"], WIDTH
    rows = np.memmap(data.DIR / data.FILES[0], mode="r", dtype="<f4", shape=shape)
    x = rows.astype(np.float64, subok=False)
    del rows
    with np.load(data.DIR / data.FILES[1], allow_pickle=False) as table:
        meta = {k: table[k] for k in table.files}
    assert len(meta["starts"]) == info["questions"] and len(x) == len(meta["labels"])
    w, record = solve(x, meta)
    # Compare the compiled readout with the optimized log window weights.
    compiled = w.copy()
    compiled[-SCALARS:] *= record["scale"]
    expected = x @ compiled
    del x
    actual = np.empty_like(expected)
    raw = np.memmap(data.DIR / data.FILES[0], mode="r", dtype="<f4", shape=shape)
    for i in range(0, len(raw), 1024):
        actual[i : i + 1024] = raw[i : i + 1024].astype(np.float64) @ w
    drift = float(np.abs(expected - actual).max())
    assert drift < 1e-9 and b == bindings(pin) and record["initial"] >= record["objective"]
    with VECTOR.open("xb") as f:
        f.write(w.astype("<f8").tobytes())
    ok = record["gradient_max"] < 1e-4
    write(
        OUT,
        dict(
            bindings=b,
            weights=sha(VECTOR),
            bytes=VECTOR.stat().st_size,
            entries=len(w),
            total=info["model"]["parameters"] + len(w),
            windows=len(actual),
            questions=len(meta["starts"]),
            compiled_error=drift,
            cost=c.cpu_cost(cg, t),
            admitted=ok,
            **record,
        ),
    )
    print("terminal", ok, sha(OUT), flush=True)
    if not ok:
        raise RuntimeError("Precision criterion failed")


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
