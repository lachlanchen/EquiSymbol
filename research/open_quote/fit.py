"""One terminal pass. Frozen language tensors and matched training addresses are verified twice."""

from time import perf_counter
import sys
import torch
from safetensors.torch import load_file, save
from research.answer_runs import study as old
from research.phrase_ink import learn
from research.following_ink import batches

from . import training as a, course, study as s
from .study import c

FITS = ("shared", "free")


def records(history, plan):
    for i, (v, g) in enumerate(zip(history, plan.tolist(), strict=True)):
        yield dict(
            step=i + 1,
            batch=g,
            multiplier=batches.times(i, len(plan)),
            mean_nats=v[0],
            grad=v[1],
            hits=int(v[2]),
            decisions=int(v[3]),
            local=int(v[4]),
            local_hits=int(v[5]),
        )


def fit(net, tables, data, it, steps):
    started = perf_counter()
    opt = a.optimizer(tables)
    history = []
    for i, group in enumerate(it):
        inputs = a.batch(data, group, net.output.device)
        history.append(a.step(net, tables, inputs, opt, batches.times(i, steps)))
        if (i + 1) % 128 == 0 or i == 0 or i + 1 == steps:
            print(
                "trained",
                i + 1,
                steps,
                history[-1].tolist(),
                round(perf_counter() - started, 2),
                flush=True,
            )
    stats = a.summarize(history)
    assert stats["steps"] == steps
    stats["seconds"] = perf_counter() - started
    return torch.stack(history).cpu().tolist(), stats


def main(arm, pin, previous=None):
    if arm not in FITS or (arm == "free") != (previous is not None):
        raise ValueError("Fit Shared first and Free second")
    t, b = s.begin(
        arm,
        *a.FILES,
        s.R / "fit.py",
        s.R / "preflight.py",
        c.check(s.path("preflight"), pin),
        c.check(old.path("fit"), course.FIT),
        *([c.check(s.path("shared"), previous)] if previous else []),
        gpu=True,
    )
    meter = old.earlier.energy.energy()
    pre = s.read("preflight", pin)
    doc = s.read("course", pre["course"])
    ix, data = course.read(doc)
    order, plan = a.schedule(ix, pre["cap"])
    for k, x in ((learn.ORDER, order), (learn.BATCH, plan)):
        assert s.file(pre, k).read_bytes() == x.astype("<i4").tobytes()
    assert len(plan) == pre["terminal_steps"]
    if previous:
        before = s.read("shared", previous)
        assert before["preflight"] == pin and before["initial"] == pre["initial"]
    tape = course.course.tapes()
    start = perf_counter()
    net = a.attach(tape)
    elapsed = perf_counter() - start
    digest = a.frozen(net)
    assert digest == pre["body"]
    table = a.create(net, tape, arm)
    assert (
        a.frames(table) == pre["initial"]
        and a.digest(table.state_dict()) == pre["probes"][arm]["state"]
    )
    sizes = table.sizes()
    assert sizes["fitted"] == {"shared": 5123, "free": 655488}[arm]
    print("restored", arm, elapsed, sizes, flush=True)
    history, result = fit(net, table, data, a.take(ix, order, plan), len(plan))
    assert (
        result["targets"] == doc["totals"]["targets"]
        and result["local"] == doc["totals"]["locals_written"]
    )
    assert all(torch.isfinite(v).all() for v in table.state_dict().values())
    assert digest == a.frozen(net) and not any(
        p.grad is not None for p in net.parameters()
    )
    terminal = a.frames(table)
    assert terminal != pre["initial"]
    path = arm + ".safetensors"
    raw = save({k: v.cpu().contiguous() for k, v in table.state_dict().items()})
    journal = arm + ".jsonl.gz"
    files = {
        journal: c.rows(s.W / journal, records(history, plan)),
        path: c.install(s.W / path, lambda f: f.write(raw)),
    }
    fresh = a.create(net, tape, arm)
    fresh.load_state_dict(load_file(str(s.W / path)), strict=True)
    assert a.frames(fresh) == terminal
    cache = a.compare(net, fresh, ix, data)
    print("trained", result, terminal, flush=True)
    s.finish(
        arm,
        t,
        b,
        board=meter,
        files=files,
        preflight=pin,
        previous=previous,
        course=pre["course"],
        load=elapsed,
        initial=pre["initial"],
        body=digest,
        terminal=terminal,
        train=result,
        cache=cache,
        rates=a.RATES,
        parameters=sizes,
        bytes=len(raw),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
