"""Train on the identical Ordinary batches with the two conditional strip costs."""

import gc
import sys
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file, save

from research.carried_answer.restore import replay as reproduce
from research.answer_address.train import signature
from research.answer_bridge import learning as bridge
from research.retained_actions import train as rehearse

from research.crossed_lessons import learning as learn, study as parent
from research.crossed_lessons.train import restore as original_restore, INITIAL
from equisymbol.phrase_reader import INTERVAL
from .loss import edge_cost
from . import study as s
from .study import c


def dependencies():
    return [
        *learn.dependencies(),
        s.R / "train.py",
        s.R / "loss.py",
        "tests/test_quote_ends.py",
        c.check(parent.path("ordinary"), s.ORDINARY),
        c.check(parent.path("course"), s.COURSE),
    ]


def verify_targets(book):
    """One owner of each start. All target occurrences have identical extent."""
    row, col = np.nonzero(book.labels >= 0)
    doc = book.index[row, 5]
    begin, extra = np.divmod(book.labels[row, col], INTERVAL)
    start = begin - book.index[row, 1]
    assert np.all((book.index[row, 3] <= start) & (start < book.index[row, 4]))
    assert np.all(start + extra < book.index[row, 2])
    assert len(np.unique(doc)) == book.n and np.all(doc[:-1] <= doc[1:])
    same = doc[:-1] == doc[1:]
    assert np.all(extra[:-1][same] == extra[1:][same])
    assert np.unique(np.stack((row, start), axis=1), axis=0).shape[0] == len(row)
    return dict(questions=book.n, sites=len(row), max_width=int(extra.max()) + 1)


def update(net, teacher, opt, lessons, task, i, n):
    if task.part < 4:
        return rehearse.update(net, teacher, opt, lessons, task, i, n), None
    if task.part == 6:
        assert lessons[6] is lessons[5]
        task = learn.Task(5, task.batch)
    assert task.part in (4, 5)
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group["lr"] = group["peak"] * bridge.old.ramp(i, n)
    lesson = lessons[task.part]
    args, labels = lesson.packet(task.batch)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(*args)
    errors = learn.law.objective(out, args[2], *labels)
    if task.part == 5:
        extra, _ = bridge.pair_loss(out, args[2], labels, task.batch, lesson)
        # Each pair contributes half a loss. Split it over its two members.
        errors = errors + extra.repeat_interleave(2) * (0.25)
    paired = edge_cost(
        out.positive.log_view,
        out.positive.log_quote,
        args[2].page,
        args[0].sizes[:, 0],
        args[1],
        labels[0],
        INTERVAL,
    )
    errors = errors + paired
    errors.mean().backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    yes = out.log_odds.detach().sigmoid()
    quote = out.positive.log_kind[:, 0].detach().exp() * yes
    result = torch.stack(
        [
            errors.detach().sum(),
            errors.detach().amax(),
            norm,
            quote.sum(),
            (yes - quote).sum(),
            (1 - yes).sum(),
        ]
    )

    return torch.cat((result, result.new_zeros(2))), paired.detach()


def restore():
    old = parent.read("ordinary", s.ORDINARY)
    assert old["verified"] and old["course"] == s.COURSE and old["initial"] == INITIAL
    state = original_restore(s.COURSE, "ordinary")
    assert state[5] == old["plan"] and state[5]["batches"] == 12432
    return state


def preflight(pin):
    stage = "preflight"
    tick, b = s.begin(
        stage, *dependencies(), c.check(s.path("population"), pin), gpu=True
    )
    board = s.energy.energy()
    net, old, opt, lessons, plan, info, shape, initial = restore()
    assert s.read("population", pin)["verified"]
    proof = [verify_targets(x) for x in lessons[4:6]]
    checks = []
    batch6 = [z for z in plan if z.part == 6]
    for task in [
        *bridge.probes(lessons, plan),
        *[max(batch6, key=lambda t: t.batch.estimates[i]) for i in range(2)],
    ]:
        gap = learn.prior.check(net, lessons, task)
        compare = bridge.inspect(net, lessons, task) if task.part in (5, 6) else None
        stats, edge = update(net, old, opt, lessons, task, len(plan) // 4, len(plan))
        if edge is not None:
            assert torch.isfinite(edge).all() and float(edge.min()) >= -1e-4
        row = rehearse.inspect(stats[None])[0]
        assert row[2] > 0 and not any(p.grad is not None for p in old.parameters())
        checks.append(
            dict(
                part=task.part,
                n=len(task.batch.documents),
                max_error=gap,
                comparison=compare,
                conditional=float(edge.mean()) if edge is not None else None,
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
        course=s.COURSE,
        population=pin,
        valid=proof,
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
    tick, b = s.begin(arm, *dependencies(), c.check(s.path("preflight"), pin), gpu=True)
    board = s.energy.energy()
    pilot = s.read("preflight", pin)
    net, teacher, opt, lessons, steps, info, shape, initial = restore()
    assert pilot["verified"] and pilot["initial"] == initial and info == pilot["plan"]
    assert [verify_targets(x) for x in lessons[4:6]] == pilot["valid"]
    measurements = torch.zeros(len(steps), device="cuda")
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
        log[i], edge = update(net, teacher, opt, lessons, z, i, len(steps))
        if edge is not None:
            measurements[i] = edge.sum()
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
    values = measurements.cpu().numpy()
    assert np.isfinite(values).all() and values.min() >= -0.001 and values.max() > 0
    files["conditional.npy"] = c.install(
        s.W / "conditional.npy", lambda f: np.save(f, values, allow_pickle=False)
    )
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
                mean_conditional=float(
                    values[[z.part == k for z in steps]].sum(dtype="f8") / n
                ),
            )
        )
    s.finish(
        arm,
        tick,
        b,
        board=board,
        preflight=pin,
        population=pilot["population"],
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
