"""Validate learning paths on practice examples before the paired terminal runs."""

import gc
import sys
import numpy as np
import torch

from . import learn as a, study as s
from .study import c


def check(arm, course):
    fit = a.Learn(arm)
    batch = course.batch(1)
    replay, plain, other, mask, y = batch
    assert mask.any(1).all() and not mask.all(1).any()
    assert plain.shape == other.shape == (48, 32, 768) and (plain != other).any()
    assert y.shape[0] == 96 and replay.shape == plain.shape
    assert all(
        torch.equal(x, y0) for x, y0 in zip(batch[:4], course.batch(1)[:4], strict=True)
    )
    legacy = a.previous.Course.batch(course, 1)
    assert torch.equal(replay, legacy[0]) and np.array_equal(y, legacy[-1])
    for k in (1, 2, 3):
        assert torch.equal(batch[k][:12], legacy[k][:12])
        assert not torch.equal(batch[k][12:], legacy[k][12:])
    assert (arm == "predict") == bool(fit.temporary)
    title = a.f.parameters(fit.net)
    initial = fit.initial
    objectives = []
    for j in (1, 769, a.TOTAL):
        vals = fit.step(j, course.batch(j))
        assert vals[0] > 0 and vals[2] > 0
        assert (vals[1] > 0) == (arm == "predict")
        objectives.append(vals)
        if arm == "predict":
            assert not any(p.grad is not None for p in fit.teacher.parameters())
            assert all(p.grad is not None for p in fit.predictor.parameters())
            assert torch.isfinite(fit.predictor.occlusion.grad).all()
    assert np.isfinite(objectives).all() and a.f.old.code(fit.net) != initial
    if arm == "predict":
        assert a.f.old.code(fit.teacher) == initial
    blob = a.f.payload(fit.net)
    drift = a.f.restore("pair", blob, fit.net, plain)
    del fit
    gc.collect()
    assert a.f.old.code(a.restore()) == initial
    return dict(
        initial=initial,
        parameters=title,
        test=objectives,
        restore=drift,
        geometry=[c.digest(u.cpu().numpy().tobytes()) for u in batch[:4]],
        reset=True,
    )


def main(pin):
    t, b = s.begin("preflight", *a.bindings(pin), s.R / "preflight.py", gpu=True)
    meter = s.energy.energy()
    course = a.Course(pin)
    obs = {arm: check(arm, course) for arm in s.ARMS}
    for k in ("initial", "parameters", "geometry"):
        assert all(r[k] == obs["pressure"][k] for r in obs.values())
    assert obs["pressure"]["test"][0][0] == obs["predict"]["test"][0][0]
    s.finish(
        "preflight",
        t,
        b,
        board=meter,
        course=course.trace,
        pens=pin,
        runs=obs,
        qualified=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
