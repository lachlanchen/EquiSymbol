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


def profile(net):
    n = sum(p.numel() for p in net.parameters())
    extra = sum(p.numel() for p in net.decision.parameters())
    return dict(
        trainable=n,
        base=n - extra,
        additional=extra,
        with_front_end=c.read(s.DEEP)["parameters"] + extra,
    )


def inputs(pin):
    receipt = s.read("course", pin)
    c.verify(receipt["files"])
    lesson = l.Lesson(receipt, "train")
    batches = [lesson.plan(k) for k in range(l.EPOCHS)]
    hashes = [l.digest(epoch) for epoch in batches]
    steps = [a for epoch in batches for a in epoch]
    assert len(hashes) == len(set(hashes)) == l.EPOCHS
    desc = dict(
        plans=hashes,
        updates=len(steps),
        steps=list(map(len, batches)),
        samples=lesson.n * l.EPOCHS,
        views=lesson.views * l.EPOCHS,
        marks=receipt["counts"]["train"]["marks"] * l.EPOCHS,
        padded=list(map(int, np.sum([r.estimates for r in steps], 0))),
        largest=max(len(t.windows) for t in steps),
        longest=max(t.slots for t in steps),
    )
    print("prepared", desc, flush=True)
    return receipt, lesson, steps, desc


def sample(d, plan):
    # Maximize three different actual memory determinants, and include a multi-window page.
    return list(
        dict.fromkeys(
            max(range(len(plan)), key=lambda j: fn(plan[j]))
            for fn in (
                lambda step: step.estimates[0],
                lambda step: step.estimates[1],
                lambda step: step.slots,
                lambda step: len(step.documents),
            )
        )
    )


def verify(lesson, step):
    """Decode a full batch with an independent scalar view of its ownership."""
    (f, r), (prior, groups, targets, codes) = lesson.read(step)
    groups = groups.cpu().tolist()
    target = targets.cpu().tolist()
    prior = prior.cpu().numpy()
    flags = f.marks.cpu().numpy()
    tokens = f.words.cpu().numpy()
    bounds = r.cpu().numpy()
    sites = 0
    for row, a in zip(groups, step.documents, strict=True):
        i, views, lang, q, n = map(int, lesson.pages[a])
        plan = m.windows(n, q)
        assert len(plan) == views
        active = [j for j in row if j >= 0]
        assert len(active) == views
        assert np.isclose(np.exp(prior[active]).sum(), 1)
        for j, w in zip(active, plan, strict=True):
            assert tuple(bounds[j]) == w.bounds
            assert np.isclose(prior[j], np.log((w.stop - w.first) / n))
            count = w.size + q
            assert 0 <= flags[j, :count].max() < 32768
            assert ((flags[j, :count] & 1023) < len(tokens[j])).all()
            for address in target[j]:
                if address < 0:
                    continue
                lo, k = divmod(address, m.INTERVAL)
                first = w.origin + lo - q
                assert address == q * m.INTERVAL + w.address(first, first + k + 1)
                sites += 1
    assert len(groups) == len(step.documents)
    return sites


def preflight(course):
    t, b = s.begin(
        "preflight",
        s.R / "train.py",
        "tests/test_window_reader.py",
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
    assert arm in s.ARMS and (arm == "joint") == bool(other)
    pre = s.read("preflight", pin)
    assert pre["verified"]
    links = [s.path("preflight")]
    if other:
        ref = s.read("local", other)
        assert ref["verified"] and ref["pin"] == pin
        links.append(s.path("local"))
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
    records = torch.empty((len(steps), 4), device="cuda")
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
