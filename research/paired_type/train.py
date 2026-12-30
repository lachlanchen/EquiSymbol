"""Train the specified terminal networks once each. No restarts or checkpoint choice."""

import sys
import gc
import io
from time import perf_counter

import numpy as np
import torch
from . import learning as m, study as s
from .study import c


def main(arm, pin, other=None):
    pre = s.read("preflight", pin)
    assert pre["qualified"] and (
        arm == "pair" and other is None or arm == "table" and other is not None
    )
    t, b = s.begin(
        arm,
        *m.files(pre["material"]),
        s.R / "preflight.py",
        s.R / "train.py",
        c.check(s.path("preflight"), pin),
        gpu=True,
    )
    if other:
        first = s.read("pair", other)
        assert first["preflight"] == pin and first["steps"] == m.TOTAL
        b.update(c.pins([c.check(s.path("pair"), other)]))
    board = s.energy.energy()
    data = s.read("material", pre["material"])
    x, y = m.arrays(data)
    order, description = m.order()
    assert description == pre["course"]
    ix = torch.from_numpy(order).long().to(x.device)
    fit = m.Fit(arm)
    init = pre["arms"][arm]
    assert (
        init["initial"] == fit.initial and m.parameters(fit.net) == init["parameters"]
    )
    probes = [m.diagnostic(fit.net, x, y)]
    logs = []
    print(arm, probes[0], flush=True)
    start = perf_counter()
    for j in range(m.TOTAL):
        step = j + 1
        loss, norm = fit.step(step, x[ix[j]], y[order[j]])
        logs.append([step, m.rate(step), loss, norm, perf_counter() - start])
        if step % 256 == 0:
            print(
                arm,
                step,
                round(perf_counter() - start, 2),
                round(loss, 6),
                round(norm, 5),
                flush=True,
            )
        if step % m.PERIOD == 0:
            z = m.diagnostic(fit.net, x, y)
            probes.append(z)
            print(
                "epoch",
                len(probes) - 1,
                [round(z[k]["cer"], 5) for k in ("english", "chinese", "balanced")],
                flush=True,
            )
    duration = perf_counter() - start
    assert (
        len(logs) == m.TOTAL and len(probes) == m.EPOCHS + 1 and np.isfinite(logs).all()
    )
    terminal = m.old.code(fit.net)
    assert terminal != fit.initial
    blob = m.payload(fit.net)
    drift = m.restore(arm, blob, fit.net, x[m.section()])
    del x, fit
    gc.collect()
    name = arm + ".safetensors"
    trace = arm + ".npy"
    ledger = io.BytesIO()
    np.save(ledger, np.asarray(logs, dtype="<f8"), allow_pickle=False)
    files = {
        name: c.install(s.W / name, lambda f: f.write(blob)),
        trace: c.install(s.W / trace, lambda f: f.write(ledger.getvalue())),
    }
    s.finish(
        arm,
        t,
        b,
        board=board,
        preflight=pin,
        other=other,
        arm=arm,
        files=files,
        grid=data["files"][m.m.GRID],
        course=description,
        initial=init["initial"],
        parameters=init["parameters"],
        state=terminal,
        steps=m.TOTAL,
        duration=duration,
        examples=m.TOTAL * m.BATCH,
        bytes=len(blob),
        passes=m.EPOCHS,
        rate_max=0.0008,
        rate_min=0.00004,
        diagnostics=probes,
        log_keys=["step", "rate", "ctc", "norm", "time"],
        restore=drift,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
