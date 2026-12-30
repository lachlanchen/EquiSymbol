"""Full-course admission and two final-only matched fits."""

import gc
import sys
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save

from . import learning as l
from . import study as s
from .learning import m
from .study import c

from research.reading_windows.train import profile, sample, verify
from .learning import inputs


def preflight(course):
    t, b = s.begin(
        "preflight",
        s.R / "train.py",
        "tests/test_set_reading.py",
        *l.files(),
        gpu=True,
    )
    board = s.energy.energy()
    _, d, steps, plan = inputs(course)
    candidates = sample(d, steps)
    checked = [verify(d, steps[k]) for k in candidates]
    runs = {}
    initial = None
    for arm in s.ARMS:
        net = l.init("cuda")
        stamp = l.signature(net)
        if initial is None:
            initial = stamp
        assert initial == stamp
        params = profile(net)
        opt = l.make_opt(net)
        trace = []
        for k in candidates:
            record = l.update(net, opt, d, steps[k], len(steps) // 4, len(steps), arm)
            assert torch.isfinite(record).all() and record[2] > 0
            present = all(v.grad is not None for v in net.parameters())
            assert present
            trace.append(record.tolist())
        assert l.signature(net) != stamp
        runs[arm] = trace
        del opt, net
        gc.collect()
    assert params["trainable"] == 22185959
    assert l.signature(l.init("cpu")) == initial
    print("passed", params, checked, runs, flush=True)
    s.finish(
        "preflight",
        t,
        b,
        board=board,
        course=course,
        parameters=params,
        plan=plan,
        initial=initial,
        runs=runs,
        batches=candidates,
        addresses=checked,
        verified=True,
    )


def fit(pin, arm, other=None):
    assert arm in s.ARMS and (arm == "pooled") == bool(other)
    pre = s.read("preflight", pin)
    assert pre["verified"]
    links = [s.path("preflight")]
    if other:
        ref = s.read("first", other)
        assert ref["verified"] and ref["pin"] == pin
        links.append(s.path("first"))
    t, b = s.begin(arm, s.R / "train.py", *l.files(), *links, gpu=True)
    board = s.energy.energy()
    _, data, steps, plan = inputs(pre["course"])
    assert pre["plan"] == plan
    net = l.init("cuda")
    assert l.signature(net) == pre["initial"] and profile(net) == pre["parameters"]
    opt = l.make_opt(net)
    path = arm + ".safetensors"
    trace = arm + "-steps.npy"
    assert not any((s.W / p).exists() for p in (path, trace))
    records = torch.empty((len(steps), 4), dtype=torch.float64, device="cuda")
    torch.cuda.synchronize()
    start = perf_counter()
    last = 0
    docs = 0
    visits = np.zeros(data.n, "i4")
    for i, step in enumerate(steps):
        records[i] = l.update(net, opt, data, step, i, len(steps), arm)
        docs += len(step.documents)
        visits[step.documents] += 1
        if not i or not ((i + 1) % 512) or i + 1 == len(steps):
            values = records[last : i + 1].cpu().numpy()
            assert np.isfinite(values).all() and (values[:, 2] > 0.0).all()
            print(
                arm,
                i + 1,
                len(steps),
                round(perf_counter() - start, 2),
                round(float(values[:, 0].sum()) / docs, 5),
                round(float(values[:, 1].sum()) / docs, 5),
                round(float(values[:, 2].max()), 4),
                flush=True,
            )
            last = i + 1
            docs = 0
    table = records.cpu().numpy().copy()
    wall = perf_counter() - start
    assert np.isfinite(table).all() and np.all(visits == l.EPOCHS)
    assert all(torch.isfinite(v).all() for v in net.parameters())
    before = l.signature(net)
    assert before != pre["initial"]
    files = {
        trace: c.install(s.W / trace, lambda f: np.save(f, table, allow_pickle=False))
    }
    new = net.eval().cpu()
    files[path] = c.install(s.W / path, lambda f: f.write(save(new.state_dict())))
    clone = l.init("cpu").eval()
    clone.load_state_dict(load_file(str(c.check(s.W / path, files[path]))), strict=True)
    assert before == l.signature(clone)
    ix = next(iter(steps))
    with torch.inference_mode():
        inputs0 = tuple(data.read(data.batch([int(ix.documents[0])]))[0])
        f, r = inputs0
        x = m.Field(*(v.cpu() for v in f))
        r = r.cpu()
        row = m.summarize(clone(x, r))
        assert torch.equal(row, m.summarize(new(x, r))) and torch.isfinite(row).all()
        # Confirm every candidate logit, including the nonwinning addresses.
        left, right = clone(x, r), new(x, r)
        assert all(torch.equal(a, b) for a, b in zip(left, right, strict=True))
        restored = c.digest(row.numpy().tobytes())
    epochs = []
    k = 0
    for size in plan["steps"]:
        frame = table[k : k + size]
        epochs.append(
            dict(
                nll=float(frame[:, 0].astype("f8").sum() / data.n),
                language=float(frame[:, 1].astype("f8").sum() / data.n),
                grad_peak=float(frame[:, 2].max()),
            )
        )
        k += size
    print(arm, wall, epochs, files, flush=True)
    s.finish(
        arm,
        t,
        b,
        board=board,
        pin=pin,
        course=pre["course"],
        files=files,
        other=other,
        parameters=pre["parameters"],
        plan=plan,
        initial=pre["initial"],
        terminal=before,
        restored=restored,
        seconds=wall,
        epochs=epochs,
        verified=True,
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        preflight(sys.argv[1])
    else:
        fit(*sys.argv[1:])
