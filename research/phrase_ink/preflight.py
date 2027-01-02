"""Check actual update capacity and cached vs full answer histories before fitting."""

import gc
import time
import sys
import torch
from equisymbol.phrase_ink import restore, write
from . import study as s, course, learn
from .study import c
from .learn import old, batches


@torch.no_grad()
def prefixes(net, abc, ix, data):
    checks = []
    # Three real FIT contexts. These are supplied prefixes, not benchmark queries.
    fit = ix[ix[:, 0] % 1024 != 0]
    for row in fit[:3]:
        _, i, x, y, _, _ = row.tolist()
        line = tuple(data[i : i + x].tolist())
        logits, state = write.begin(net, [line])
        for j in range(min(y, 6)):
            top = logits.float().argmax(1).item()
            if j > 0:
                ref, _ = write.begin(net, [line])
                left, right = logits.float(), ref.float()
                checks.append(
                    dict(
                        position=j,
                        maximum=float((left - right).abs().max()),
                        mean=float((left - right).abs().mean()),
                        correct=top == right.argmax(1).item(),
                        cosine=float(torch.cosine_similarity(left, right).item()),
                    )
                )
            action = int(data[i + x + j])
            if action:
                line = line + (action,)
                logits, state = write.after(net, state, [action])
    assert checks and min(v["cosine"] for v in checks) > 0.99
    return checks


def room(net, ix, data, cap):
    order, plan = batches.schedule(ix, cap)
    tasks = list(batches.values(ix, order, plan))
    # Worst visible projection and worst allocated context, including padding.
    positions = max(range(len(tasks)), key=lambda i: plan[i, 0] * plan[i, 1])
    labels = max(range(len(tasks)), key=lambda i: tasks[i][0][:, old.TARGET].sum())
    opt = learn.optimizer(net)
    record = []
    for i in (positions, labels):
        v = learn.run(net, data, tasks[i], opt)
        ticks = learn.summary([v])
        record.append(dict(i=i, batch=plan[i].tolist(), **ticks))
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm() > 0
        for p in net.parameters()
        if p.requires_grad
    )
    return order, plan, record


def main(pin):
    t, b = s.begin(
        "preflight",
        *learn.BINDINGS,
        s.R / "preflight.py",
        c.check(s.path("course"), pin),
        gpu=True,
    )
    course_doc = s.read("course", pin)
    ix, data, abc = course.open_data(course_doc)
    board = s.earlier.energy.energy()
    start = time.perf_counter()
    net = restore.restore(abc)
    initial = learn.signature(net)
    params = net.count()
    assert params["adapted"] == 18 * 8 * (2560 * 2 + 4096 + 1024)
    print(
        "restored", params, initial, round(time.perf_counter() - start, 3), flush=True
    )
    before = net.delta_state()
    h = prefixes(net, abc, ix, data)
    print(
        "history",
        len(h),
        sum(v["correct"] for v in h),
        min(v["cosine"] for v in h),
        flush=True,
    )
    cap = course.CAP
    exhausted = []
    while cap >= 512:
        try:
            order, plan, record = room(net, ix, data, cap)
            break
        except torch.cuda.OutOfMemoryError:
            exhausted.append(cap)
        net.zero_grad(set_to_none=True)
        net.load_delta(before)
        cap //= 2
        gc.collect()
        torch.cuda.empty_cache()
    else:
        raise RuntimeError("No batch fits")
    assert learn.signature(net) != initial
    net.zero_grad(set_to_none=True)
    net.load_delta(before)
    assert learn.signature(net) == initial
    files = {}
    for name, v in ((learn.ORDER, order), (learn.BATCH, plan)):
        files[name] = c.install(
            s.W / name, lambda f: f.write(v.astype("<i4").tobytes())
        )
    print("passed", cap, len(plan), record, flush=True)
    s.finish(
        "preflight",
        t,
        b,
        board=board,
        course=pin,
        bank=course_doc["bank"],
        params=params,
        initial=initial,
        files=files,
        checks=record,
        cache=h,
        exhausted=exhausted,
        cap=cap,
        updates=len(plan),
        training=course_doc["train"],
        base=restore.WEIGHTS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
