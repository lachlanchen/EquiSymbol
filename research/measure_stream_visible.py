"""Real optimization probes. Both runs begin from the same authenticated reader."""

import sys
from time import perf_counter
import numpy as np
import torch
from research import schedule_stream_visible as z
from research import stream_visible_loop as loop
from research.stream_legend import sha, write
from research.train_stream_corpus import energy
from research.train_stream_pages import state_hash
from research.stream_runtime import job

# Share GPU1 with the workstation's existing services. Use the same
# lower maximum in both timing trials and in the final fit.
BUDGET = 0.65
TIMED = 80
WARM = 12


def path(boards):
    return z.data.PUBLIC / f"check-{boards}.json"


def extremes(schedule):
    table = schedule.batch
    n = table["n"].astype("<i8")
    n = (n + 1) // 2
    s, t = table["s"], table["t"]
    stats = [
        s,
        t,
        n * s,
        n * t,
        n * (s + t),
        n * s * t,
        n * (s // 4 + t),
        n * t * t,
        n * s * s,
        n,
        table["active"],
        table["method"],
    ]
    # Include short-tail handling on the same ranks as ordinary batches.
    solitary = np.flatnonzero(table["n"] == 1)
    return sorted({int(v.argmax()) for v in stats} | set(map(int, solitary[:2])))


def fingerprint(m):
    stamp = state_hash(m.writer)
    if len(set(m.owner.objects(stamp))) != 1:
        raise ArithmeticError("Writer mismatch across cards")
    return stamp


def run(owner, batches, replay):
    start = perf_counter()
    dest = path(owner.world)
    if dest.exists():
        raise FileExistsError(dest)
    prior = energy(owner.gpus)
    code = loop.sources()
    if owner.master:
        z.seal(batches)
    owner.barrier()
    bank = z.stages()
    probe = loop.Materials.load(owner, replay)
    original = fingerprint(probe)
    if owner.master:
        print("start", original, probe.writer.sizes(), round(perf_counter() - start, 3), flush=True)
    trial = extremes(bank[0])
    rng = np.random.default_rng(z.SEED + 7831)
    checks = [("boundaries", bank[0].subset(trial)), ("warm", bank[0].subset(slice(0, WARM)))]
    for j, layer in enumerate(bank):
        checks.append((str(j), layer.subset(rng.choice(len(layer.batch), size=TIMED, replace=False))))
    trace = []
    count = 0
    for label, items in checks:
        torch.cuda.synchronize()
        owner.barrier()
        begin = perf_counter()
        history = []
        for i in range(len(items.batch)):
            count += 1
            lr = loop.rates(count, 50000)
            r = loop.update(probe, items, i, count, lr)
            history.append(r)
            if label == "boundaries":
                torch.cuda.synchronize()
                if owner.master:
                    print(
                        "shape", items.batch[i].tolist(), torch.cuda.max_memory_allocated(), flush=True
                    )
        torch.cuda.synchronize()
        owner.barrier()
        wall = perf_counter() - begin
        values = torch.stack(history)
        report = loop.accumulated(owner, values.sum(0), items)
        reduced = owner.sum(values)
        if not torch.isfinite(reduced).all():
            raise ArithmeticError("Nonfinite optimizer probe")
        metrics = items.describe()
        assert reduced[:, 1].tolist() == items.batch["active"].tolist()
        mean = wall / len(history)
        entry = dict(
            group=label,
            wall=wall,
            mean=mean,
            counts=metrics,
            reference=report,
            slots_per_second=(metrics["inputs"] + metrics["actions"]) / wall,
            actions_per_second=metrics["actions"] / wall,
            batches=[
                [int(b["n"]), int(b["s"]), int(b["t"]), float(v[0] / v[1]), float(v[-1])]
                for b, v in zip(items.batch, reduced.cpu(), strict=True)
            ],
        )
        trace.append(entry)
        if owner.master:
            print("measured", label, count, round(mean, 5), round(report["loss"], 5), flush=True)
    current = fingerprint(probe)
    if current == original:
        raise ArithmeticError("No parameter update")
    assert all(p.grad is not None and p.grad.isfinite().all() for p in probe.writer.parameters())
    assert all(not p.requires_grad and p.grad is None for p in probe.interpreter.parameters())
    elapsed = loop.cost(owner, start)
    if owner.master:
        assert code == loop.sources()
        _, estimate = z.select(bank, [x["mean"] for x in trace[2:]])
        release = dict(
            plan=batches,
            replay=replay,
            encoder=probe.weights,
            code=code,
            retained=False,
            allocator_fraction=BUDGET,
            parameters=probe.writer.sizes(),
            frozen_reader=sum(p.numel() for p in probe.interpreter.parameters()),
            gpus=owner.gpus,
            updates=count,
            first=original,
            last=current,
            trace=trace,
            projection=estimate,
            energy=[prior, energy(owner.gpus)],
            cost=elapsed,
        )
        write(dest, release)
        print("reset", sha(dest), estimate, flush=True)


def main(pin, replay):
    with job(BUDGET) as owner:
        run(owner, pin, replay)


if __name__ == "__main__":
    main(*sys.argv[1:])
