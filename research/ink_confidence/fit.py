"""A single double-precision ridge logistic fit for each feature set."""

from __future__ import annotations

import sys
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

from equisymbol import ink_confidence as ic
from research.document_reading import assess, geometry
from . import study as s, observe, reserve

STATE = s.LOCAL / "confidence.json"


def objective(w, x, y):
    z = x @ w
    return float(np.logaddexp(0.0, z).sum() - z @ y + w[1:] @ w[1:] * 0.5)


def grad(w, x, y):
    g = x.T @ (expit(x @ w) - y)
    g[1:] += w[1:]
    return g


def hessian(w, x, y):
    p = expit(x @ w)
    h = x.T @ ((p * (1.0 - p))[:, None] * x)
    h[1:, 1:] += np.eye(len(w) - 1)
    return h


def fit(x, y, width):
    assert x.shape[1] == len(ic.FEATURES) and len(x) == len(y) and np.isfinite(x).all()
    assert set(y) == {0.0, 1.0}
    v = x[:, :width]
    mu = v.mean(axis=0)
    sd = v.std(axis=0)
    sd[v.min(axis=0) == v.max(axis=0)] = 1.0
    z = np.clip((v - mu) / sd, -8.0, 8.0)
    v = np.column_stack([np.ones(len(y)), z])
    result = minimize(
        objective,
        np.zeros(width + 1),
        args=(v, y),
        jac=grad,
        hess=hessian,
        method="trust-exact",
        options=dict(gtol=1e-7, maxiter=200),
    )
    size = float(np.linalg.norm(grad(result.x, v, y), ord=np.inf))
    minimum = float(np.linalg.eigvalsh(hessian(result.x, v, y))[0])
    assert size < 1e-5 and minimum > 0 and np.isfinite(result.fun)
    record = dict(
        names=list(ic.FEATURES[:width]),
        center=mu.tolist(),
        scale=sd.tolist(),
        weights=result.x.tolist(),
    )
    restored = ic.Predictor.restore(record, width)
    drift = float(np.max(np.abs(expit(v @ result.x) - [restored(row) for row in x])))
    assert drift < 1e-12
    return record, dict(
        features=width,
        iterations=int(result.nit),
        gradient=size,
        hessian_minimum=minimum,
        objective=result.fun,
        drift=drift,
    )


def main(pin):
    t, b = s.begin(
        "fit",
        s.path("observe"),
        s.CODE,
        "research/document_reading/assess.py",
        "research/document_reading/credit.py",
    )
    seen = s.read("observe", pin)
    assert seen["reader"] == s.PAGE and seen["qualified"]
    docs = s.read("reserve", seen["reserve"])
    _, answers = geometry.training_indices()
    result = []
    for q, r in zip(
        s.rows(docs, reserve.DATA), s.rows(seen, observe.DATA), strict=True
    ):
        assert all(q[k] == r[k] for k in ("page", "id", "document"))
        a = answers[q["id"]]
        assert (a["data_split"], a["docId"], a["question"]) == (
            "train",
            r["page"],
            q["question"],
        )
        if r["features"] is None:
            continue
        m = assess.measures(r["output"]["text"], a["answers"])
        result.append((r["features"], m["exact"]))
    assert len(result) == seen["eligible"]
    x, y = map(lambda z: np.asarray(z, dtype=np.float64), zip(*result))
    table, stats = {}, {}
    for k, width in ic.ARMS.items():
        table[k], stats[k] = fit(x, y, width)
    stamp = s.c.save(
        STATE,
        dict(reader=s.PAGE, format="ink-confidence/1", cut=ic.THRESHOLD, models=table),
    )
    ic.restore(STATE, stamp, s.PAGE)
    s.end(
        "fit",
        t,
        b,
        [STATE],
        observe=pin,
        reader=s.PAGE,
        n=len(y),
        success=int(y.sum()),
        stats=stats,
        bytes=STATE.stat().st_size,
        cut=ic.THRESHOLD,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
