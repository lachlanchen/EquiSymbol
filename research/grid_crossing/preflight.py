"""Check supervised gradients and serialization. No state leaves the preflight."""

import gc
import sys
import torch
import numpy as np
from . import learn as a, study as s
from .study import c


def inspect(arm):
    course = a.Course(arm)
    fit = a.Learn(arm)
    x, front, paint, mask, y = course.batch(1)
    for t, u in zip((x, front, paint, mask), course.batch(1)[:4], strict=True):
        assert torch.equal(t, u)
    assert y.shape[0] == 96 and front.shape == paint.shape == x.shape == (48, 32, 768)
    ids = course.order[0]
    hit = (ids[48:] - a.f.m.N) < a.CHANGE
    assert hit.any() and np.array_equal(y[:48], course.y[ids[:48]])
    assert np.array_equal(y[48:][~hit], course.y[ids[48:][~hit]])
    if course.cover:
        assert np.array_equal(
            y[48:, 1:25][hit], course.new[0, (ids[48:] - a.f.m.N)[hit]]
        )
    else:
        assert np.array_equal(y, course.y[ids])
    vals = []
    for i in (1, 769, a.TOTAL):
        row = fit.step(i, course.batch(i))
        assert row[0] > 0 and row[1] == 0 and row[2] > 0
        vals.append(row)
        if arm in ("cross", "row"):
            assert all(
                torch.isfinite(t.grad).all() and t.grad.count_nonzero()
                for t in fit.net.refine.contrast.parameters()
            )
    assert np.isfinite(vals).all() and a.f.old.code(fit.net) != fit.initial
    info = a.f.parameters(fit.net)
    assert info["camera"] == (2044285 if arm in ("cross", "row") else 2019774)
    drift = a.restore(arm, a.f.payload(fit.net), fit.net, paint)
    assert drift < 1e-4
    initial = fit.initial
    del fit
    gc.collect()
    assert a.f.old.code(a.start(arm)) == initial
    test = dict(
        initial=initial,
        parameters=info,
        restore=drift,
        reset=True,
        geometry=[c.digest(v.cpu().numpy().tobytes()) for v in (x, front, paint, mask)],
        targets=c.digest(y.tobytes()),
        test=vals,
        course=course.trace,
        exposure=course.info,
    )
    print(arm, test["parameters"], vals[0], flush=True)
    return test


def main(pin):
    doc = s.read("source", pin)
    assert doc["selected"] >= 2
    t, b = s.begin("preflight", *a.bindings(pin), gpu=True)
    board = s.energy.energy()
    runs = {arm: inspect(arm) for arm in s.ARMS}
    assert runs["repeat"]["course"] == runs["cover"]["course"]
    assert runs["repeat"]["geometry"][0] == runs["cover"]["geometry"][0]
    assert runs["repeat"]["geometry"][2] != runs["cover"]["geometry"][2]
    for k in ("geometry", "targets", "course", "exposure"):
        assert runs["cover"][k] == runs["row"][k] == runs["cross"][k]
    assert runs["row"]["initial"] == runs["cross"]["initial"]
    nll = np.array([runs[k]["test"][0][0] for k in ("cover", "row", "cross")])
    assert np.ptp(nll) < 1e-5
    s.finish(
        "preflight",
        t,
        b,
        board=board,
        source=pin,
        course=runs["repeat"]["course"],
        qualified=True,
        runs=runs,
    )


if __name__ == "__main__":
    main(sys.argv[1])
