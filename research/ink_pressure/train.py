"""One fixed continuation. Only the terminal checkpoint is eligible."""

import gc
from hashlib import sha256
import io
import sys
from time import perf_counter

import numpy as np
from . import learn as a, study as s
from .study import c


def main(arm, pin, earlier=None):
    pre = s.read("preflight", pin)
    assert pre["qualified"] and arm in s.ARMS
    t, b = s.begin(
        arm,
        *a.bindings(pre["pens"]),
        s.R / "preflight.py",
        s.R / "train.py",
        c.check(s.path("preflight"), pin),
        gpu=True,
    )
    index = s.ARMS.index(arm)
    if index:
        name = s.ARMS[index - 1]
        run = s.read(name, earlier)
        assert run["preflight"] == pin and run["steps"] == a.TOTAL
        b.update(c.pins([c.check(s.path(name), earlier)]))
    else:
        assert earlier is None
    meter = s.energy.energy()
    course = a.Course(pre["pens"])
    assert course.trace == pre["course"]
    fit = a.Learn(arm)
    first = pre["runs"][arm]
    assert (
        fit.initial == first["initial"]
        and a.f.parameters(fit.net) == first["parameters"]
    )
    probes = [a.f.diagnostic(fit.net, course.x, course.y)]
    logs = []
    print(arm, "before", probes[0]["nll"], flush=True)
    presented = sha256()
    start = perf_counter()
    for step in range(1, a.TOTAL + 1):
        batch = course.batch(step)
        for v in batch:
            payload = v if isinstance(v, np.ndarray) else v.cpu().numpy()
            presented.update(payload.tobytes())
        vals = fit.step(step, batch)
        logs.append([step, a.rate(step), *vals, perf_counter() - start])
        if step % 256 == 0:
            print(
                arm,
                step,
                round(perf_counter() - start, 2),
                *[round(x, 5) for x in vals],
                flush=True,
            )
        if step % a.PERIOD == 0:
            z = a.f.diagnostic(fit.net, course.x, course.y)
            probes.append(z)
            print(
                "pass",
                len(probes) - 1,
                [round(z[k]["cer"], 5) for k in ("english", "chinese", "balanced")],
                flush=True,
            )
    elapsed = perf_counter() - start
    assert (
        len(logs) == a.TOTAL
        and np.isfinite(logs).all()
        and len(probes) == a.previous.s.EPOCHS + 1
    )
    if index and presented.hexdigest() != run["presentations"]:
        raise ArithmeticError("The matched draws changed")
    state = a.f.old.code(fit.net)
    assert state != fit.initial
    blob = a.f.payload(fit.net)
    extra = fit.temporary
    drift = a.f.restore("pair", blob, fit.net, course.x[a.f.section()])
    del fit
    gc.collect()
    save = io.BytesIO()
    np.save(save, np.array(logs, dtype="<f8"), allow_pickle=False)
    model = arm + ".safetensors"
    trace = arm + ".npy"
    files = {
        model: c.install(s.W / model, lambda w: w.write(blob)),
        trace: c.install(s.W / trace, lambda w: w.write(save.getvalue())),
    }
    s.finish(
        arm,
        t,
        b,
        board=meter,
        arm=arm,
        files=files,
        initial=first["initial"],
        grid=course.data["files"][a.f.m.GRID],
        parameters=first["parameters"],
        presentations=presented.hexdigest(),
        pens=pre["pens"],
        training_only=extra,
        course=course.trace,
        earlier=earlier,
        preflight=pin,
        state=state,
        steps=a.TOTAL,
        examples=a.TOTAL * a.B,
        passes=a.previous.s.EPOCHS,
        duration=elapsed,
        bytes=len(blob),
        diagnostics=probes,
        log_keys=["step", "rate", "ctc", "prediction", "preclip_norm", "elapsed"],
        restore=drift,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
