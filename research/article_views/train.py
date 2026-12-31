"""Hold all visual evidence fixed and vary only the view supervision."""

import sys
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import load_file, save
from equisymbol import window_reader as m, window_system as ws
from .law import losses
from research.reading_windows import learning as l, train as old
from research.customer_questions import emit as start
from . import study as s
from .lesson import Lesson
from .study import c


def update(net, opt, lesson, step, i, total, across):
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:
        g["lr"] = l.ramp(i, total) * g["peak"]
    features, y = lesson.read(step)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        reading = net(*features)
    inside, owner, ll = losses(reading, *y)
    nll = inside + owner if across else inside
    loss = (nll + 0.05 * ll).sum() / 16
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    return torch.stack(
        [
            nll.detach().sum(),
            ll.detach().sum(),
            norm,
            inside.detach().sum(),
            owner.detach().sum(),
        ]
    )


def fit(stage, pin, *other):
    preflight = stage == "preflight"
    arm = stage
    assert stage in ("preflight", "Inside", "Across")
    assert len(other) == int(stage == "Across")
    extra = s.path("course" if preflight else "preflight")
    t, b = s.begin(
        stage,
        s.ROOT / "train.py",
        s.ROOT / "lesson.py",
        s.ROOT / "course.py",
        s.ROOT / "law.py",
        *l.files(),
        l.s.R / "train.py",
        extra,
        start.s.ROOT / "emit.py",
        start.s.ROOT / "study.py",
        gpu=True,
    )
    prior, h = start.replay("joint", start.s.JOINT)
    joint = c.read(ws.DEFAULT / ws.RELEASE, prior["weights"]["joint"])
    parent = c.check(ws.DEFAULT / "joint.safetensors", joint["arms"]["joint"]["state"])
    b.update(h)
    b.update(c.pins([ws.DEFAULT / ws.RELEASE, parent]))
    src = pin
    if not preflight:
        pre = s.read("preflight", pin)
        assert pre["verified"]
        src = pre["course"]
    doc = s.read("course", src)
    board = s.energy.energy()
    data = Lesson(doc, "train")
    epochs = [data.plan(e) for e in range(3)]
    assert [l.digest(v) for v in epochs] == doc["passes"]
    plan = dict(steps=list(map(len, epochs)), hashes=doc["passes"], visits=data.n * 3)
    steps = sum(epochs, [])
    assert len(steps) == doc["steps"] and data.n * 3 == doc["visits"]
    if other:
        inside = s.read("Inside", other[0])
        assert inside["plan"] == plan and inside["pin"] == pin and inside["verified"]
        b.update(c.pins([s.path("Inside")]))
    net = l.init("cuda")
    net.load_state_dict(load_file(str(parent)), strict=True)
    parameters = old.profile(net)
    assert parameters == joint["parameters"]
    initial = l.signature(net)
    opt = l.make_opt(net)
    torch.manual_seed(s.SEED)
    if preflight:
        probes = [steps[0], max(steps, key=lambda a: a.estimates[0])]
        assert len(steps) > 1
        costs = {}
        for method in ("Inside", "Across"):
            costs[method] = []
            for j, step in enumerate(probes):
                v = (
                    update(net, opt, data, step, j, len(steps), method == "Across")
                    .cpu()
                    .tolist()
                )
                assert np.isfinite(v).all() and v[2] > 0 and min(v[3:]) >= 0
                assert abs(v[0] - v[3] - int(method == "Across") * v[4]) < 0.001
                costs[method].append(v)
            assert l.signature(net) != initial
            del opt
            net.load_state_dict(load_file(str(parent)), strict=True)
            net.zero_grad(set_to_none=True)
            torch.manual_seed(s.SEED)
            assert l.signature(net) == initial
            opt = l.make_opt(net)
        assert np.allclose(
            costs["Inside"][0][3:], costs["Across"][0][3:], rtol=2e-3, atol=1.0e-3
        )
        return s.finish(
            stage,
            t,
            b,
            board=board,
            course=src,
            initial=initial,
            parameters=parameters,
            plan=plan,
            steps=costs,
            reset=True,
            verified=True,
        )
    assert (
        initial == pre["initial"]
        and parameters == pre["parameters"]
        and plan == pre["plan"]
    )
    path = s.model(arm)
    trace = arm + "-steps.npy"
    assert not any((s.WORK / p).exists() for p in (path, trace))
    records = torch.empty((len(steps), 5), device="cuda")
    torch.cuda.synchronize()
    start_time = perf_counter()
    last = 0
    docs = 0
    visits = np.zeros(data.n, "i4")
    for i, step in enumerate(steps):
        records[i] = update(net, opt, data, step, i, len(steps), arm == "Across")
        docs += len(step.documents)
        visits[step.documents] += 1
        if not i or not ((i + 1) % 512) or i + 1 == len(steps):
            values = records[last : i + 1].cpu().numpy()
            assert np.isfinite(values).all() and (values[:, 2] > 0.0).all()
            print(
                arm,
                i + 1,
                len(steps),
                round(perf_counter() - start_time, 2),
                round(float(values[:, 0].sum()) / docs, 5),
                round(float(values[:, 1].sum()) / docs, 5),
                round(float(values[:, 2].max()), 4),
                flush=True,
            )
            last = i + 1
            docs = 0
    table = records.cpu().numpy().copy()
    wall = perf_counter() - start_time
    assert np.isfinite(table).all() and np.all(visits == 3)
    assert all(torch.isfinite(v).all() for v in net.parameters())
    before = l.signature(net)
    assert before != pre["initial"]
    files = {
        trace: c.install(
            s.WORK / trace, lambda f: np.save(f, table, allow_pickle=False)
        )
    }
    new = net.eval().cpu()
    files[path] = c.install(s.WORK / path, lambda f: f.write(save(new.state_dict())))
    clone = l.init("cpu").eval()
    clone.load_state_dict(
        load_file(str(c.check(s.WORK / path, files[path]))), strict=True
    )
    assert before == l.signature(clone)
    ix = next(iter(steps))
    with torch.inference_mode():
        inputs0 = tuple(data.read(data.batch([int(ix.documents[0])]))[0])
        f, r = inputs0
        x = m.Field(*(v.cpu() for v in f))
        r = r.cpu()
        row = m.summarize(clone(x, r))
        assert torch.equal(row, m.summarize(new(x, r))) and torch.isfinite(row).all()
        restored = c.digest(row.numpy().tobytes())
    epochs = []
    k = 0
    for size in plan["steps"]:
        frame = table[k : k + size]
        epochs.append(
            dict(
                nll=float(frame[:, 0].astype("f8").sum() / data.n),
                local=float(frame[:, 3].astype("f8").sum() / data.n),
                view=float(frame[:, 4].astype("f8").sum() / data.n),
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
        visits=plan["visits"],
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
    fit(*sys.argv[1:])
