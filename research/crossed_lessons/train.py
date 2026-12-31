"""Fit both question schedules, discarding the shared optimizer probe."""

import gc
import sys
from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save

from research.carried_answer.restore import replay as reproduce
from research.answer_address.train import parameters, signature
from research.answer_bridge import learning as bridge
from research.retained_actions import train as rehearse

from . import learning as learn
from . import study as s
from .study import c

# Full state of the previously evaluated Carry reader.
INITIAL = "8e8f44b1c55d4a9353bd442e67b98d80a567fc412c5072b83a494c6bacd88b70"


def update(net, teacher, opt, lessons, task, i, n):
    if task.part < 4:
        assert s.COEFFICIENT == rehearse.s.COEFFICIENT
        return rehearse.update(net, teacher, opt, lessons, task, i, n)
    if task.part == 6:
        lessons = (*lessons[:5], lessons[6])
        task = learn.Task(5, task.batch)
    assert task.part in (4, 5)
    loss = bridge.update("paired", net, opt, lessons, task, i, n)
    return torch.cat([loss, loss.new_zeros(2)])


def restore(pin, arm):
    lessons, plan, info = learn.schedule(pin, arm)
    net = learn.initial()
    frozen = deepcopy(net).eval().requires_grad_(False)
    assert signature(net) == signature(frozen) == INITIAL
    shape = parameters(net)
    assert shape["all"] == shape["trained"] == 26678215
    return net, frozen, learn.optimizer(net), lessons, plan, info, shape, INITIAL


def preflight(pin):
    stage = "preflight"
    tick, b = s.begin(stage, *learn.dependencies(), gpu=True)
    board = s.energy.energy()
    net, old, opt, lessons, plan, info, shape, initial = restore(pin, "crossed")
    checks = []
    batch6 = [z for z in plan if z.part == 6]
    for task in [
        *bridge.probes(lessons, plan),
        *[max(batch6, key=lambda t: t.batch.estimates[i]) for i in range(2)],
    ]:
        gap = learn.prior.check(net, lessons, task)
        compare = bridge.inspect(net, lessons, task) if task.part in (5, 6) else None
        stats = update(net, old, opt, lessons, task, len(plan) // 4, len(plan))
        row = rehearse.inspect(stats[None])[0]
        assert row[2] > 0 and not any(p.grad is not None for p in old.parameters())
        checks.append(
            dict(
                part=task.part,
                n=len(task.batch.documents),
                max_error=gap,
                comparison=compare,
                step=row.tolist(),
            )
        )
    assert signature(net) != initial == signature(old)
    del net, old, opt
    gc.collect()
    torch.cuda.empty_cache()
    assert signature(learn.initial("cpu")) == initial
    s.finish(
        stage,
        tick,
        b,
        board=board,
        course=pin,
        initial=initial,
        parameters=shape,
        plan=info,
        checks=checks,
        verified=True,
    )


def main(arm, pin):
    if arm == "preflight":
        return preflight(pin)
    assert arm in s.FITS
    tick, b = s.begin(arm, *learn.dependencies(), s.path("preflight"), gpu=True)
    board = s.energy.energy()
    pilot = s.read("preflight", pin)
    net, teacher, opt, lessons, steps, info, shape, initial = restore(
        pilot["course"], arm
    )
    assert pilot["verified"] and pilot["initial"] == initial
    assert info["digest"] == pilot["plan"]["matching"][arm]
    for k in info:
        if k not in ("windows", "digest"):
            assert info[k] == pilot["plan"][k], k
    assert info["windows"][:6] == pilot["plan"]["windows"][:6]
    if arm == "ordinary":
        assert info["windows"][5] == info["windows"][6]
    else:
        assert info == pilot["plan"]
    log = torch.empty((len(steps), 8), device="cuda")
    visits = [np.zeros(x.n, dtype=np.int32) for x in lessons]
    trace, model, order_file = (
        arm + "-updates.npy",
        arm + ".safetensors",
        arm + "-order.bin",
    )
    assert all(not (s.W / k).exists() for k in [trace, model])
    files = {}
    torch.cuda.synchronize()
    start = perf_counter()
    count = at = 0
    for i, z in enumerate(steps):
        log[i] = update(net, teacher, opt, lessons, z, i, len(steps))
        visits[z.part][z.batch.documents] += 1
        count += len(z.batch.documents)
        if not i or (i + 1) % 384 == 0 or i + 1 == len(steps):
            data = rehearse.inspect(log[at : i + 1])
            print(
                arm,
                i + 1,
                len(steps),
                round(perf_counter() - start, 2),
                round(float(data[:, 0].sum()) / count, 5),
                round(float(data[:, 2].max()), 4),
                round(float(data[:, 6].sum()) / count, 6),
                flush=True,
            )
            at = i + 1
            count = 0
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    assert signature(teacher) == initial and all(
        p.grad is None for p in teacher.parameters()
    )
    assert (visits[4] == s.EPOCHS).all() and all((row == 1).all() for row in visits[5:])
    assert all((row <= 1).all() for row in (visits[0], visits[1], visits[3]))
    assert all(torch.isfinite(x).all() for x in net.parameters())
    assert [int(x.sum()) for x in visits] == info["presented"]
    store = rehearse.inspect(log)
    net.eval().cpu()
    terminal = signature(net)
    assert terminal != initial

    def order(stream):
        for step in steps:
            stream.write(step.stamp())

    files[order_file] = c.install(s.W / order_file, order)
    assert files[order_file] == info["digest"]
    files[trace] = c.install(
        s.W / trace, lambda f: np.save(f, store, allow_pickle=False)
    )
    files[model] = c.install(s.W / model, lambda f: f.write(save(net.state_dict())))
    check = learn.initial("cpu")
    check.load_state_dict(
        load_file(str(c.check(s.W / model, files[model]))), strict=True
    )
    assert signature(check) == terminal
    replay, resolution = reproduce(lessons, net, check.eval())
    report = []
    for k, n in enumerate(info["presented"]):
        part = store[[z.part == k for z in steps]]
        prob = part[:, 3:6].sum(0, dtype="f8") / n
        kl = float(part[:, 6].sum(dtype="f8") / n)
        assert abs(prob.sum() - 1) < 1e-5 and (kl > 0 if k < 4 else kl == 0)
        report.append(
            dict(
                updates=len(part),
                mean_loss=float(part[:, 0].sum(dtype="f8") / n),
                max_loss=float(part[:, 1].max()),
                action_mass=prob.tolist(),
                mean_kl=kl,
            )
        )
    s.finish(
        arm,
        tick,
        b,
        board=board,
        preflight=pin,
        course=pilot["course"],
        parent=s.PIN,
        parameters=shape,
        coefficient=s.COEFFICIENT,
        initial=initial,
        terminal=terminal,
        plan=info,
        seconds=elapsed,
        files=files,
        visits=[int(x.sum()) for x in visits],
        training=report,
        restored=replay,
        normalization=resolution,
        trace=[
            "total_loss",
            "max_loss",
            "grad_norm",
            "quote",
            "number",
            "empty",
            "total_kl",
            "min_kl",
        ],
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
