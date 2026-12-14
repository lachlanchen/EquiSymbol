"""Measure the same original batches on one and two physical cards.

Gradient parity uses the complete first update before any optimization.
No weights or optimizer trajectory move from a timing run to a fit.
"""

import sys
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from research import schedule_stream_visible as z
from research import stream_cursive_loop as loop
from research.stream_legend import sha, read, write
from research.train_stream_corpus import energy
from research.stream_runtime import job
from research.measure_stream_visible import BUDGET, TIMED, WARM, extremes, fingerprint


def path(boards):
    return loop.PUBLIC / f"check-{boards}.json"


def data(boards):
    return loop.PRIVATE / f"gradient-{boards}.safetensors"


def comparison(one, other):
    if set(one) != set(other):
        raise ValueError("Changed gradient layout")
    a, b = (torch.cat([g[k].flatten().double() for k in sorted(g)]) for g in (one, other))
    d = a - b
    err = dict(maximum=float(d.abs().max()), norm=float(a.norm()), relative=float(d.norm() / a.norm()))
    if not 0 <= err["relative"] <= 1e-4 or not err["norm"] > 0:
        raise ArithmeticError(err)
    return err


def pullback(bank, pair):
    reports = []
    gradients = []
    for m in pair:
        tally = loop.gradients(m, bank[0], 0, 1, loop.rates(1, 50000), amp=False)
        reports.append(m.owner.sum(tally).cpu())
        grad = {k: p.grad.detach().cpu().clone() for k, p in m.writer.named_parameters()}
        gradients.append(grad)
        m.optimizer.zero_grad(set_to_none=True)
    if not torch.equal(*reports):
        raise ArithmeticError("Different first prediction statistics")
    assert reports[0][1] == bank[0].batch[0]["active"]
    level = gradients[1]
    merged = dict(level)
    pen = merged.pop("inverse")
    if not pen.norm() > 0:
        raise ArithmeticError("Probe must include drawing")
    name = "page.eye.0.weight"
    merged[name] = merged[name] + pen
    norm = comparison(gradients[0], merged)
    arrays = {
        arm + "." + key: tensor
        for arm, grad in zip(loop.ARMS, gradients, strict=True)
        for key, tensor in grad.items()
    }
    return dict(
        aggregate=reports[0].tolist(),
        tied_sum=norm,
        input_norm=float(level[name].norm()),
        drawing_norm=float(pen.norm()),
    ), arrays


@torch.no_grad()
def predictions(bank, pair):
    """Require exact predicted registers and ink before optimization."""
    m = pair[0]
    checks = []
    for lane in range(m.owner.rank, 2, m.owner.world):
        b = loop.sample(bank[0], 0, 1, "fit", lane, m, True)
        args = (b.roles, b.history, b.first, b.ink)
        expected = m.writer(b.pixels, *args)
        compact = m.writer(b.pixels[:, :, 128:], *args)
        replica = pair[1].writer(b.pixels, *args)
        for p, q, r in zip(expected, compact, replica, strict=True):
            if not torch.equal(p, q) or not torch.equal(q, r):
                raise ArithmeticError("Changed initial predictions under sharing or tiling")
        checks.append([lane, [v.numel() for v in expected]])
    return sorted(row for group in m.owner.objects(checks) for row in group)


def trial(owner, bank, probe, start):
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

    return dict(
        encoder=probe.weights,
        parameters=probe.writer.sizes(),
        frozen_reader=sum(p.numel() for p in probe.interpreter.parameters()),
        updates=count,
        first=original,
        last=current,
        trace=trace,
    )


def run(owner, sheet_pin, prior_pin=None):
    start = perf_counter()
    first = energy(owner.gpus)
    dest = path(owner.world)
    if dest.exists():
        raise FileExistsError(dest)
    if owner.world == 2:
        if not prior_pin or sha(path(1)) != prior_pin:
            raise ValueError("Compare with the completed single-device check")
        record = read(path(1))
        if (
            record["code"] != loop.sources()
            or record["sheet"] != sheet_pin
            or sha(data(1)) != record["gradient"]
        ):
            raise ValueError("Incompatible gradient reference")
    if owner.master:
        loop.seal(sheet_pin)
    owner.barrier()
    code = loop.sources()
    bank = z.stages()
    pair = []
    for arm in loop.ARMS:
        pair.append(loop.Materials.load(owner, arm, sheet_pin, pair[0] if pair else None))
    lanes = predictions(bank, pair)
    assert [x[0] for x in lanes] == [0, 1]
    report, arrays = pullback(bank, pair)
    if owner.master:
        loop.PRIVATE.mkdir(exist_ok=True, parents=True)
        save_file(arrays, str(data(owner.world)))
    owner.barrier()
    if owner.world == 2:
        report["single_vs_two"] = comparison(load_file(str(data(1))), arrays)
    elif prior_pin is not None:
        raise ValueError("Unexpected reference")
    results = {}
    for arm, m in zip(loop.ARMS, pair, strict=True):
        results[arm] = trial(owner, bank, m, start)
        if owner.world == 2 and results[arm]["first"] != record["arms"][arm]["first"]:
            raise ValueError("Initial weights changed")
    elapsed = loop.cost(owner, start)
    if owner.master:
        assert code == loop.sources()
        release = dict(
            design=loop.REG,
            plan=loop.BATCHES,
            reference=prior_pin,
            sheet=sheet_pin,
            replay=loop.REPLAY,
            code=code,
            retained=False,
            allocator_fraction=BUDGET,
            gpus=owner.gpus,
            lanes=lanes,
            checks=report,
            gradient=sha(data(owner.world)),
            arms=results,
            energy=[first, energy(owner.gpus)],
            cost=elapsed,
        )
        write(dest, release)
        print("reset", sha(dest), report["tied_sum"], flush=True)


if __name__ == "__main__":
    with job(BUDGET) as owner:
        run(owner, *sys.argv[1:])
