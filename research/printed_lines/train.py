"""Complete matched strip fits from the beginning through the final step."""

import gc
import io
import sys
from time import perf_counter
import torch
import numpy as np
from safetensors.torch import load, save
from . import learning as l, study as s
from .study import c


def main(arm, pin, other=None):
    assert arm in l.ARMS and (other is None) == (arm == "lines")
    t, b = s.begin(
        arm,
        *l.sources(),
        s.R / "train.py",
        s.R / "preflight.py",
        c.check(s.path("preflight"), pin),
        gpu=True,
    )
    pre = s.read("preflight", pin)
    assert pre["qualified"]
    if other:
        first = s.read("lines", other)
        assert pin == first["preflight"] and first["steps"] == l.UPDATES
        b.update(c.pins([c.check(s.path("lines"), other)]))
    source = s.read("strips", pre["release"])
    board = s.energy.energy()
    x, y = l.arrays(source)
    order, ident = l.order()
    assert ident == pre["course"]
    fit = l.Fit(arm)
    assert fit.start == pre["arms"][arm]["initial"]
    assert l.parameters(fit.network) == pre["arms"][arm]["parameters"]
    images = torch.as_tensor(order.astype(np.int64), device="cuda")
    files = {}
    probes = [l.diagnostic(fit.network, x, y)]
    print(arm, 0, probes[0], flush=True)
    curve = []
    start = perf_counter()
    for j in range(l.UPDATES):
        step = j + 1
        z = fit.step(step, x[images[j]], y[order[j]])
        curve.append([step, l.rate(step), *map(float, z), perf_counter() - start])
        if step % 128 == 0:
            print(arm, step, round(perf_counter() - start, 2), z.tolist(), flush=True)
        if step % l.PERIOD == 0:
            tick = l.diagnostic(fit.network, x, y)
            probes.append(tick)
            print("diagnostic", step, tick, flush=True)
    duration = perf_counter() - start
    key = l.code(fit.network)
    assert len(curve) == l.UPDATES and len(probes) == l.EPOCHS + 1
    assert np.isfinite(curve).all() and key != fit.start
    assert all(np.isfinite(q["ctc"]) for q in probes)
    head = l.parameters(fit.head) if fit.head else 0
    size = l.parameters(fit.network)
    initial = fit.start
    name = arm + ".safetensors"
    payload = save(
        {k: v.detach().cpu().contiguous() for k, v in fit.network.state_dict().items()}
    )
    m = l.enc.Eye()
    m.load_state_dict(load(payload), strict=True)
    assert key == l.code(m)
    assert all(torch.isfinite(v).all() for v in m.state_dict().values())
    probe_images = x[: l.DIAGNOSTIC]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        before = fit.network.eval()(probe_images)
        m = m.to(device="cuda", memory_format=torch.channels_last)
        after = m.eval()(probe_images)
        assert torch.equal(after.argmax(-1), before.argmax(-1))
        drift = float((before.float() - after.float()).abs().max())
    print("restore", len(payload), drift, flush=True)
    del fit, x, m
    gc.collect()
    files[name] = c.install(s.W / name, lambda out: out.write(payload))
    key_curve = arm + "-course.npy"
    h = io.BytesIO()
    np.save(h, np.array(curve, dtype="<f8"), allow_pickle=False)
    files[key_curve] = c.install(s.W / key_curve, lambda out: out.write(h.getvalue()))
    s.finish(
        arm,
        t,
        b,
        board=board,
        files=files,
        arm=arm,
        preflight=pin,
        other=other,
        strips=pre["release"],
        alphabet=source["alphabet"],
        course=ident,
        initial=initial,
        state=key,
        parameters=size,
        predictor=head,
        teacher=size if head else 0,
        restore_drift=drift,
        steps=l.UPDATES,
        passes=l.EPOCHS,
        batch=l.BATCH,
        exposures=l.UPDATES * l.BATCH,
        glyphs=l.EPOCHS * source["marks"],
        duration=duration,
        diagnostics=probes,
        columns=[
            "step",
            "learning_rate",
            "ctc",
            "prediction",
            "gradient_norm",
            "elapsed",
        ],
        release_bytes=len(payload),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
