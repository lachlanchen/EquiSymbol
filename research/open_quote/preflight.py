"""Bound memory at the largest real groups and discard all probe updates."""

import gc
from time import perf_counter
import sys
import torch
from research.phrase_ink import learn
from research.answer_runs import study as old
from . import course, training as a, study as s
from .study import c


def room(net, tape, ix, data, cap):
    order, plan = a.schedule(ix, cap)
    seen = {}
    for vals in (
        plan[:, 0] * plan[:, 1],
        plan[:, 0] * plan[:, 2],
        plan[:, 1],
        plan[:, 0],
    ):
        selected = int(vals.argmax())
        seen[selected] = plan[selected].tolist()
    match = None
    checks = {}
    for arm in ("shared", "free"):
        baseline = a.create(net, tape, arm)
        start = a.frames(baseline)
        if match is None:
            match = start
        assert start == match
        original = a.digest(baseline.state_dict())
        opt = a.optimizer(baseline)
        history = []
        started = perf_counter()
        for i, group in enumerate(a.take(ix, order, plan)):
            if i in seen:
                history.append(
                    a.step(
                        net, baseline, a.batch(data, group, net.output.device), opt, 1
                    )
                )
        summary = a.summarize(history)
        assert (
            a.frames(baseline) != start and a.digest(baseline.state_dict()) != original
        )
        sizes = baseline.sizes()
        del baseline, opt
        fresh = a.create(net, tape, arm)
        assert a.frames(fresh) == start and a.digest(fresh.state_dict()) == original
        checks[arm] = dict(
            **summary, sizes=sizes, seconds=perf_counter() - started, state=original
        )
        del fresh
    return order, plan, dict(initial=match, probes=checks, selected=seen)


def main(pin):
    t, b = s.begin(
        "preflight",
        *a.FILES,
        s.R / "preflight.py",
        c.check(s.path("course"), pin),
        c.check(old.path("fit"), course.FIT),
        gpu=True,
    )
    meter = old.earlier.energy.energy()
    doc = s.read("course", pin)
    ix, data = course.read(doc)
    tape = course.course.tapes()
    begin = perf_counter()
    net = a.attach(tape)
    elapsed = perf_counter() - begin
    stamp = a.frozen(net)
    print("restored", stamp, elapsed, flush=True)
    frozen = a.create(net, tape, "frozen")
    cache = a.compare(net, frozen, ix, data)
    history = []
    smallest = max(1024, int((doc["longest"] + 7) // 8) * 8)
    for cap in dict.fromkeys((2048, smallest)):
        try:
            order, plan, stats = room(net, tape, ix, data, cap)
            break
        except torch.cuda.OutOfMemoryError:
            history.append(cap)
        gc.collect()
        torch.cuda.empty_cache()
    else:
        raise RuntimeError("Memory budget insufficient")
    assert stamp == a.frozen(net) and a.frames(frozen) == stats["initial"]
    assert not any(p.grad is not None for p in net.parameters())
    files = {
        k: c.install(s.W / k, lambda f: f.write(x.astype("<i4").tobytes()))
        for k, x in ((learn.ORDER, order), (learn.BATCH, plan))
    }
    print("reset", len(plan), cap, stats, flush=True)
    s.finish(
        "preflight",
        t,
        b,
        board=meter,
        files=files,
        course=pin,
        cap=cap,
        body=stamp,
        load=elapsed,
        cache=cache,
        terminal_steps=len(plan),
        oom_caps=history,
        **stats,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
