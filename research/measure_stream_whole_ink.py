"""Matched single- and two-card reset updates on the original visual schedules."""

from __future__ import annotations

import sys
from time import perf_counter
import numpy as np
import torch
from safetensors.torch import load_file, save_file

from research import measure_stream_cursive as control
from research import schedule_stream_visible as z, stream_whole_lesson as step
from research.stream_runtime import job
from research.stream_legend import sha, read, write
from research.train_stream_corpus import energy

doc = step.ink.DOC
local = step.ink.LOCAL


def path(n):
    return doc / f"probe-{n}.json"


def data(n):
    return local / f"gradient-{n}.safetensors"


@torch.inference_mode()
def inspect_batch(m, rows):
    """True stamps and full search at real controller states, plus a null state."""
    checks = []
    for lane in range(m.owner.rank, 2, m.owner.world):
        b = step.tied.sample(rows, 0, 1, "fit", lane, m, True)
        live = b.event == step.pen.DRAW
        idx = step.expected(m.interpreter, b.digits, live)
        assert live.any() and torch.equal(m.writer.pictures[idx[live]], step.old.as_bytes(b.ink[live]))
        signal = m.writer.encode(b.pixels[..., 128:], b.roles)
        full, _ = m.writer.decode(signal, b.history)
        take = full[live][:32]
        states = torch.cat((torch.zeros_like(take[:1]), take))
        head = m.writer.palette
        short = head.choose(states)
        long = head.choose(states, exhaust=True)
        if (
            not torch.equal(short.index, long.index)
            or not torch.equal(short.logp, long.logp)
            or short.index[0] != 0
        ):
            raise ArithmeticError("Changed maximum or neutral tie")
        assert torch.all(long.visited == head.groups)
        checks.append(
            dict(
                lane=lane,
                verified=int(live.sum()),
                modes=len(states),
                exhaustive=int(long.visited.sum()),
                visited=int(short.visited.sum()),
                selected=short.index.tolist(),
            )
        )
    return sorted([x for group in m.owner.objects(checks) for x in group], key=lambda t: t["lane"])


def measured(m, bank):
    first = control.fingerprint(m)
    trial = control.extremes(bank[0])
    rng = np.random.default_rng(z.SEED + 7831)
    streams = [("boundaries", bank[0].subset(trial)), ("warm", bank[0].subset(slice(0, control.WARM)))]
    for j, layer in enumerate(bank):
        streams.append(
            (str(j), layer.subset(rng.choice(len(layer.batch), size=control.TIMED, replace=False)))
        )
    reports = []
    n = 0
    for key, rows in streams:
        torch.cuda.synchronize()
        m.owner.barrier()
        t = perf_counter()
        entries = []
        for k in range(len(rows.batch)):
            n += 1
            entries.append(step.step(m, rows, k, n, 50000))
            if key == "boundaries":
                torch.cuda.synchronize()
        torch.cuda.synchronize()
        m.owner.barrier()
        elapsed = perf_counter() - t
        raw = m.owner.sum(torch.stack(entries))
        assert torch.isfinite(raw).all() and raw[:, 1].tolist() == rows.batch["active"].tolist()
        summary = step.summary(raw.sum(0), rows, training=True)
        reports.append(
            dict(
                group=key,
                mean=elapsed / len(entries),
                seconds=elapsed,
                counts=rows.describe(),
                reference=summary,
                shapes=[[int(b[k]) for k in ("n", "s", "t")] for b in rows.batch],
            )
        )
        if m.owner.master:
            print(key, n, round(reports[-1]["mean"], 6), round(summary["loss"], 5), flush=True)
    last = control.fingerprint(m)
    if first == last or not all(
        x.grad is not None and x.grad.isfinite().all() for x in m.writer.parameters()
    ):
        raise ArithmeticError("Reset probe failed")
    return dict(
        first=first, last=last, trace=reports, updates=n, parameters=m.writer.sizes(), weights=m.weights
    )


def read_probe(n, pin, page, atlas):
    if not pin or sha(path(n)) != pin:
        raise ValueError("Need an authenticated hardware test")
    r = read(path(n))
    if (
        r["page"] != page
        or r["atlas"] != atlas
        or r["design"] != step.ink.PLAN
        or r["retained"]
        or (r["code"] != step.sources() or r["gradient"] != sha(data(n)) or len(r["gpus"]) != n)
    ):
        raise ValueError("Changed probe inputs")
    return r


def run(owner, page, atlas, previous=None):
    start = perf_counter()
    first = energy(owner.gpus)
    if path(owner.world).exists() or not __debug__:
        raise ValueError("Require checked, fresh reset run")
    code = step.sources()
    if owner.master:
        step.seal(page, atlas)
    owner.barrier()
    if owner.world == 2:
        single = read_probe(1, previous, page, atlas)
    elif previous is not None:
        raise ValueError("Run the single-device probe first")
    bank = z.stages()
    m = step.Materials.load(owner, page, atlas)
    visible = inspect_batch(m, bank[0])
    v = step.gradient(m, bank[0], 0, 1, step.rates(1, 50000), amp=False)
    counts = owner.sum(v)
    assert counts[1] == bank[0].batch[0]["active"]
    grads = {k: x.grad.detach().cpu().clone() for k, x in m.writer.named_parameters()}
    assert all(g.isfinite().all() for g in grads.values())
    norms = {k: float(x.norm()) for k, x in grads.items() if k.startswith("palette.")}
    assert norms["palette.root.weight"] > 0 and len(norms) == 4
    if owner.master:
        save_file(grads, str(data(owner.world)))
    owner.barrier()
    parity = None
    if owner.world == 2:
        parity = control.comparison(load_file(str(data(1))), grads)
    result = measured(m, bank)
    images = inspect_batch(m, bank[0])
    if owner.world == 2:
        assert (
            result["first"] == single["run"]["first"] and result["weights"] == single["run"]["weights"]
        )
        for a, b in zip(result["trace"], single["run"]["trace"], strict=True):
            assert a["counts"] == b["counts"] and a["shapes"] == b["shapes"]
    cost = step.tied.cost(owner, start)
    if owner.master:
        assert code == step.sources()
        write(
            path(owner.world),
            dict(
                design=step.ink.PLAN,
                page=page,
                atlas=atlas,
                previous=previous,
                retained=False,
                gpus=owner.gpus,
                cost=cost,
                energy=[first, energy(owner.gpus)],
                initial=visible,
                arithmetic=images,
                statistics=counts.cpu().tolist(),
                gradient=sha(data(owner.world)),
                palette=norms,
                comparison=parity,
                code=code,
                run=result,
            ),
        )
        print("reset", sha(path(owner.world)), parity, flush=True)


if __name__ == "__main__":
    with job(control.BUDGET) as owner:
        run(owner, *sys.argv[1:])
