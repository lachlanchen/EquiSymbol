"""One training owner, matched schedules and terminal states only."""

import sys
from time import perf_counter
import gc
import numpy as np
import torch
from safetensors.torch import load_file, save

from research.reading_windows import train as previous
from . import study as s, learning as l
from .study import c


def parameters(model):
    counts = {
        name: sum(p.numel() for p in part.parameters())
        for name, part in model.named_children()
    }
    assert counts["base"] + counts["decision"] == 22_185_959
    n = sum(p.numel() for p in model.parameters())
    assert n == sum(counts.values())
    return dict(
        parts=counts,
        trainable=n,
        whole=n + c.read(s.old.DEEP, s.old.READER)["parameters"] - counts["base"],
    )


def arrange(pin, arm):
    setup = s.read("course", pin)
    c.verify(setup["files"])
    assert setup["lock"] == l.course.LOCK
    lesson = l.Lesson(setup, arm)
    course = [lesson.plan(epoch) for epoch in range(l.EPOCHS)]
    order = [l.source.digest(epoch) for epoch in course]
    sequence = [x for epoch in course for x in epoch]
    views = [k.batch for k in sequence]
    assert len(set(order)) == l.EPOCHS
    desc = dict(
        order=order,
        updates=len(sequence),
        steps=list(map(len, course)),
        exposures=lesson.n * l.EPOCHS,
        virtual=sum(x.skip for x in sequence),
        sequence=[l.source.digest([k.batch for k in p]) for p in course],
        views=sum(len(r.windows) for r in views),
        padded=list(map(int, np.sum([r.estimates for r in views], axis=0))),
        first=int((lesson.turns[:, 0] == 0).sum()),
        maximum=max(len(r.windows) for r in views),
    )
    return lesson, sequence, desc


def validate(lesson, steps):
    ids = previous.sample(lesson, [step.batch for step in steps])
    ids += [next(i for i, step in enumerate(steps) if step.skip)]
    checks = []
    for j in ids:
        step = steps[j]
        matched = previous.verify(lesson, step.batch)
        (_, bounds), y, order, gold = lesson.bring(step)
        assert np.array_equal(gold.cpu(), lesson.turns[step.batch.documents, 1:])
        owners = order.owner.tolist()
        bases = order.base.tolist()
        members = y[1].tolist()
        for i, original in enumerate(step.batch.documents):
            _, _, _, q, n = lesson.pages[original].tolist()
            assert n == order.length[i].item()
            wanted = l.m.windows(n, q)
            for v, w in zip((v for v in members[i] if v >= 0), wanted, strict=True):
                assert (
                    owners[v] == i
                    and bases[v] == w.origin
                    and tuple(bounds[v].tolist()) == w.bounds
                )
            root = lesson.turns[original, 0]
            p = order.previous[i].item()
            if i and root:
                assert p == i - 1 and step.batch.documents[p] == original - 1
            else:
                assert p < 0
        checks.append(dict(batch=j, copied=int(step.skip), matches=matched))
    return checks


def admission(pin):
    t, b = s.begin("preflight", *l.dependencies(), s.path("course"), gpu=True)
    board = s.energy.energy()
    arms = {}
    order = initial = shape = None
    for arm in s.ARMS:
        lesson, plan, summary = arrange(pin, arm)
        checks = validate(lesson, plan)
        net = l.initial("cuda")
        before = l.source.signature(net)
        params = parameters(net)
        if not arms:
            initial = before
            shape = params
            order = summary["order"]
        assert initial == before and params == shape and summary["order"] == order
        opt = l.optimizer(net)
        for x in checks:
            out = l.update(
                net, opt, lesson, plan[x["batch"]], len(plan) // 4, len(plan), arm
            )
            assert torch.isfinite(out).all() and out[3].item() > 0.0
            grads = net.extend[-1].weight.grad[l.attn.WORDS :]
            x["spatial_gradient"] = float(grads.float().norm())
            assert (x["spatial_gradient"] > 0) == (arm == "motion")
            assert all(p.grad is not None for p in net.parameters())
            x["values"] = out.tolist()
        assert l.source.signature(net) != before
        arms[arm] = dict(plan=summary, checks=checks)
        print(arm, summary, params, flush=True)
        del opt, net, lesson, plan
        gc.collect()
        torch.cuda.empty_cache()
    assert arms["words"]["plan"] == arms["motion"]["plan"]
    assert l.source.signature(l.initial("cpu")) == initial
    s.finish(
        "preflight",
        t,
        b,
        board=board,
        course=pin,
        initial=initial,
        parameters=shape,
        arms=arms,
        verified=True,
    )


def fit(pin, arm, *pins):
    assert arm in s.ARMS
    pre = s.read("preflight", pin)
    assert pre["verified"]
    links = [s.path("preflight")]
    for j, (key, h) in enumerate(zip(s.ARMS[: s.ARMS.index(arm)], pins, strict=True)):
        check = s.read(key, h)
        assert (
            check["pin"] == pin
            and check["previous"] == list(pins[:j])
            and check["verified"]
        )
        links.append(s.path(key))
    t, b = s.begin(arm, *l.dependencies(), *links, gpu=True)
    board = s.energy.energy()
    lesson, steps, config = arrange(pre["course"], arm)
    assert pre["arms"][arm]["plan"] == config
    net = l.initial("cuda")
    assert (
        l.source.signature(net) == pre["initial"]
        and parameters(net) == pre["parameters"]
    )
    opt = l.optimizer(net)
    state = arm + ".safetensors"
    trace = arm + "-loss.npy"
    assert not any((s.W / f).exists() for f in (state, trace))
    log = torch.empty((len(steps), 5), device="cuda")
    torch.cuda.synchronize()
    begun = perf_counter()
    first = count = 0
    visits = np.zeros(lesson.n, "i4")
    for i, step in enumerate(steps):
        log[i] = l.update(net, opt, lesson, step, i, len(steps), arm)
        visits[step.live] += 1
        count += len(step.live)
        if i == 0 or not ((i + 1) % 384) or i + 1 == len(steps):
            values = log[first : i + 1].cpu().numpy()
            assert np.isfinite(values).all() and (values[:, 3] > 0).all()
            print(
                arm,
                i + 1,
                len(steps),
                round(perf_counter() - begun, 2),
                *[round(float(v) / count, 4) for v in values[:, :2].sum(0)],
                round(float(values[:, 3].max()), 4),
                flush=True,
            )
            first = i + 1
            count = 0
    table = log.cpu().numpy().copy()
    elapsed = perf_counter() - begun
    assert np.isfinite(table).all() and np.all(visits == l.EPOCHS)
    assert all(torch.isfinite(p).all() for p in net.parameters())
    before = l.source.signature(net)
    assert before != pre["initial"]
    net.eval().cpu()
    files = {
        trace: c.install(s.W / trace, lambda f: np.save(f, table, allow_pickle=False)),
        state: c.install(s.W / state, lambda f: f.write(save(net.state_dict()))),
    }
    new = l.initial("cpu").eval()
    new.load_state_dict(load_file(str(c.check(s.W / state, files[state]))), strict=True)
    assert before == l.source.signature(new)
    with torch.inference_mode():
        step = steps[0].batch
        (f, q), _ = lesson.read(lesson.batch([int(step.documents[0])]))
        x = l.m.Field(*(v.cpu() for v in f))
        r = q.cpu()
        a = l.attn.summary(net(x, r))
        assert torch.equal(a, l.attn.summary(new(x, r))) and torch.isfinite(a).all()
        restored = c.digest(a.numpy().tobytes())
    epochs = []
    k = 0
    for size in config["steps"]:
        block = table[k : k + size]
        epochs.append(
            dict(
                means=(block[:, :3].sum(0, dtype="f8") / lesson.n).tolist(),
                max_gradient=float(block[:, 3].max()),
            )
        )
        k += size
    assert k == len(table)
    s.finish(
        arm,
        t,
        b,
        board=board,
        initial=pre["initial"],
        parameters=pre["parameters"],
        previous=list(pins),
        course=pre["course"],
        pin=pin,
        plan=config,
        seconds=elapsed,
        restored=restored,
        files=files,
        epochs=epochs,
        terminal=before,
        verified=True,
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        admission(sys.argv[1])
    else:
        fit(*sys.argv[1:])
