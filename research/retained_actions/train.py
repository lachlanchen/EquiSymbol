"""Repeat the full Separate run. Earlier batches keep all their supervised labels."""

from copy import deepcopy
import gc
import sys
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save

from research.answer_address.restore import reproduce
from research.answer_address.train import parameters, signature, check_costs
from research.answer_bridge import learning as learn
from research.reading_quantities.learning import finer
from research.return_value.learning import direct
from . import study as s
from .study import first, c
from .loss import relative


def dependencies():
    return [
        *learn.dependencies(),
        first.R / "train.py",
        first.path("separate"),
        s.path("panel"),
        s.R / "train.py",
        s.R / "loss.py",
        "tests/test_retained_actions.py",
    ]


def supervised(out, lesson, task, args, labels):
    if task.part < 2:
        return learn.law.objective(out, args[2], *labels)
    if task.part == 2:
        return finer(out, labels[1], lesson.expressions_for(task.batch), labels[-1])
    assert task.part == 3
    return direct(out, lesson.labels(task.batch), labels[-1])


def update(net, teacher, opt, lessons, task, i, n):
    if task.part >= 4:
        summary = learn.update("separate", net, opt, lessons, task, i, n)
        return torch.cat([summary, summary.new_zeros(2)])
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group["lr"] = group["peak"] * learn.old.ramp(i, n)
    lesson = lessons[task.part]
    args, labels = lesson.packet(task.batch)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        old = teacher(*args)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(*args)
    base = supervised(out, lesson, task, args, labels)
    keep = relative(old, out, args[2].page)
    errors = base + s.COEFFICIENT * keep
    errors.mean().backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    yes = out.log_odds.detach().sigmoid()
    quote = out.positive.log_kind[:, 0].detach().exp() * yes
    return torch.stack(
        [
            errors.detach().sum(),
            errors.detach().amax(),
            norm,
            quote.sum(),
            (yes - quote).sum(),
            (1 - yes).sum(),
            keep.detach().sum(),
            keep.detach().amin(),
        ]
    )


def inspect(costs):
    data = check_costs(costs)
    assert data[:, 7].min() >= -2.0e-5
    return data


def restore(pin):
    assert s.read("panel", pin)["qualification"]
    earlier = first.read("read", s.CONTROL)
    separate = first.read("separate", earlier["weights"][0])
    lessons, plan, info = learn.schedule(s.COURSE)
    assert info == separate["plan"] and info["batches"] == 10668
    assert info["rehearsal_batches"] == 3050
    stamp = first.file(separate, "separate-batches.bin")
    assert c.sha(stamp) == info["digest"]
    with stamp.open("rb") as f:
        for task in plan:
            gold = task.stamp()
            assert f.read(len(gold)) == gold
        assert not f.read(1)
    net = learn.initial()
    frozen = deepcopy(net).eval().requires_grad_(False)
    assert signature(net) == signature(frozen) == separate["initial"]
    shape = parameters(net)
    assert (
        shape == separate["parameters"] and shape["all"] == shape["trained"] == 26678215
    )
    return (
        net,
        frozen,
        learn.optimizer(net),
        lessons,
        plan,
        info,
        shape,
        separate["initial"],
    )


def preflight(pin):
    stage = "preflight"
    tick, b = s.begin(stage, *dependencies(), gpu=True)
    board = s.energy.energy()
    net, old, opt, lessons, plan, info, shape, initial = restore(pin)
    checks = []
    for task in learn.probes(lessons, plan):
        gap = learn.prior.check(net, lessons, task)
        stats = update(net, old, opt, lessons, task, len(plan) // 4, len(plan))
        row = inspect(stats[None])[0]
        assert row[2] > 0 and not any(p.grad is not None for p in old.parameters())
        checks.append(
            dict(
                part=task.part,
                n=len(task.batch.documents),
                max_error=gap,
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
        panel=pin,
        initial=initial,
        parameters=shape,
        plan=info,
        checks=checks,
        verified=True,
    )


def main(arm, pin):
    if arm == "preflight":
        return preflight(pin)
    assert arm == "preserve"
    tick, b = s.begin(arm, *dependencies(), s.path("preflight"), gpu=True)
    board = s.energy.energy()
    pilot = s.read("preflight", pin)
    net, teacher, opt, lessons, steps, info, shape, initial = restore(pilot["panel"])
    assert pilot["verified"] and pilot["initial"] == initial and info == pilot["plan"]
    log = torch.empty((len(steps), 8), device="cuda")
    visits = [np.zeros(x.n, dtype=np.int32) for x in lessons]
    trace, model = "updates.npy", "preserve.safetensors"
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
            data = inspect(log[at : i + 1])
            print(
                "preserve",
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
    assert all((row == first.EPOCHS).all() for row in visits[4:])
    assert all((row <= 1).all() for row in (visits[0], visits[1], visits[3]))
    assert all(torch.isfinite(x).all() for x in net.parameters())
    assert [int(x.sum()) for x in visits] == info["presented"]
    store = inspect(log)
    net.eval().cpu()
    terminal = signature(net)
    assert terminal != initial
    files[trace] = c.install(
        s.W / trace, lambda f: np.save(f, store, allow_pickle=False)
    )
    files[model] = c.install(s.W / model, lambda f: f.write(save(net.state_dict())))
    check = learn.initial("cpu")
    check.load_state_dict(
        load_file(str(c.check(s.W / model, files[model]))), strict=True
    )
    assert signature(check) == terminal
    replay = reproduce(lessons, net, check.eval())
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
        panel=pilot["panel"],
        course=s.COURSE,
        control=s.CONTROL,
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
