"""Fit only on the complete earlier dataset of pictures and its original outcomes."""

from time import perf_counter
from zipfile import ZipFile
import sys

import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

from equisymbol import reading_support as model
from research.screen_energy import study as old, emit, grade
from research.stream_camera.seal import Packets
from . import study as s
from .study import c


def measure(event, packets):
    step = event["trace"]
    if step is None:
        assert event["reply"]["stop"] == "unavailable"
        return None
    assert event["reply"]["stop"] == step["stop"] == "complete"
    assert (
        event["reply"]["reading"] == step["answer"]["sha"]
        and event["reply"]["raw"] == step["original"]["sha"]
    )
    answer = packets.check(step, "answer", True)
    page = packets.check(step, "page", False)
    query = packets.check(step, "question", False)
    if step["word"] is not None:
        assert step["start"] is None and not step["boxes"]
        return None
    y = model.keys(answer)
    x = model.keys(page)
    q = model.keys(query)
    assert x[step["start"] : step["end"]] == y
    peak = step["probability"]
    return dict(
        peak=peak,
        values=model.features(q, x, peak, len(y)),
        reverse=model.features(q, x, peak, len(y), reverse=True),
    )


def fit(x, y):
    assert x.ndim == 2 and y.shape == (len(x),) and set(y.tolist()) == {0.0, 1.0}
    n = x.shape[1]
    loc = x.mean(0)
    std = x.std(0)
    scale = np.where(std > 0, std, 1)
    data = (x - loc) / scale

    def loss(w):
        z = data @ w[:n] + w[n]
        out = np.logaddexp(0, z) - y * z
        d = expit(z) - y
        return float(out.sum() + 0.5 * (w[:n] @ w[:n])), np.r_[
            data.T @ d + w[:n], d.sum()
        ]

    result = minimize(
        loss,
        np.zeros(n + 1),
        method="BFGS",
        jac=True,
        options=dict(gtol=1e-8, maxiter=500),
    )
    grad = float(abs(result.jac).max())
    assert grad < 1e-5 and np.isfinite(result.x).all()
    params = dict(
        mean=loc.tolist(),
        scale=scale.tolist(),
        weight=result.x[:n].tolist(),
        intercept=float(result.x[n]),
    )
    restored = model.Model.restore(params)
    expected = expit(data @ result.x[:n] + result.x[n])
    difference = float(np.max(abs(expected - [restored(z) for z in x])))
    assert difference < 1e-12
    return params, dict(
        iterations=int(result.nit),
        objective=float(result.fun),
        gradient=grad,
        probability_delta=difference,
    )


def identity(r):
    return tuple(r[k] for k in ("id", "position", "slot", "view", "part"))


def main(pin):
    assert pin == s.CHECK
    t, b = s.begin(
        "fit",
        s.EYE,
        s.R / "fit.py",
        s.GP / "emit.py",
        s.GP / "grade.py",
        "research/stream_camera/seal.py",
        "equisymbol/visible_reply.py",
        "radial/ilm/tokens.py",
    )
    check = old.read("check", pin)
    target = old.read("result", check["result"])
    closure = old.read("closure", target["closure"])
    state = old.read("lines", closure["emissions"]["lines"])
    assert check["verified"] and closure["verified"]
    labels = {
        identity(v): v["arms"]["lines"]["physical"]
        for v in old.rows(target, grade.TABLE)
    }
    assert len(labels) == 960 and sum(labels.values()) == 518
    samples = []
    with ZipFile(old.file(state, emit.CACHE)) as bank:
        packets = Packets(bank)
        for event in old.rows(state, emit.log("lines")):
            if event["part"] == "warm":
                continue
            key = identity(dict(event["ref"], part=event["part"]))
            hit = labels.pop(key)
            out = measure(event, packets)
            assert out or not hit
            samples.append(dict(id=key, hit=hit, measure=out))
    assert not labels
    x = np.asarray([u["measure"]["values"] for u in samples if u["measure"]])
    y = np.asarray([u["hit"] for u in samples if u["measure"]], dtype="f8")
    clock = perf_counter()
    models = {}
    opt = {}
    for arm, m in [("strength", model.BASE), ("link", x.shape[1])]:
        models[arm], opt[arm] = fit(x[:, :m], y)
    elapsed = perf_counter() - clock
    private = "measurements.jsonl.gz"
    files = {private: c.rows(s.W / private, samples)}
    assert len(x) + sum(not r["measure"] for r in samples) == 960
    s.finish(
        "fit",
        t,
        b,
        previous=pin,
        trained=len(x),
        positive=int(y.sum()),
        all=len(samples),
        files=files,
        estimators=models,
        numerics=opt,
        seconds=elapsed,
    )


if __name__ == "__main__":
    main(sys.argv[1])
