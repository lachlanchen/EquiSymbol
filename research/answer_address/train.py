"""One GPU. Every training page has a ledger entry at every pass."""

import gc
import sys
from time import perf_counter
import numpy as np
from safetensors.torch import save, load_file
import torch
from research.paragraph_arithmetic.train import parameters, check_costs
from research.reading_windows.learning import signature
from . import study as s, learning as fit
from .study import c


def verify(pin):
    t, b = s.begin("preflight", *fit.dependencies(), gpu=True)
    board = s.energy.energy()
    lessons, steps, cfg = fit.arrange(pin)
    print(cfg, flush=True)
    pilots = list(fit.probes(lessons, steps))
    logs = {}
    for arm in s.ARMS:
        net = fit.initial(arm)
        before = signature(net)
        p = parameters(net)
        if not logs:
            initial, shape = before, p
        assert before == initial and shape == p and p["trained"] == p["all"]
        opt = fit.optimizer(net)
        stats = []
        for task in pilots:
            drift = fit.check(net, lessons, task)
            z = fit.update(net, opt, lessons, task, len(steps) // 4, len(steps))
            check_costs(z[None])
            assert z[2] > 0
            assert net.decision[-1].weight.grad.abs().max() > 0
            stats.append(
                dict(
                    part=task.part,
                    n=len(task.batch.documents),
                    looks=len(task.batch.windows),
                    drift=drift,
                    values=z.tolist(),
                )
            )
        assert signature(net) != initial
        logs[arm] = stats
        del opt, net
        gc.collect()
        torch.cuda.empty_cache()
    assert signature(fit.initial("page", "cpu")) == initial
    s.finish(
        "preflight",
        t,
        b,
        board=board,
        course=pin,
        plan=cfg,
        initial=initial,
        parameters=shape,
        checks=logs,
        verified=True,
    )


@torch.inference_mode()
def reproduce(lessons, net, check):
    rows = []
    for lesson in lessons:
        for i in (0, int(lesson.pages[:, 1].argmax())):
            (field, bounds, q), _ = lesson.packet(lesson.batch([i]))
            args = (
                type(field)(*(x.cpu() for x in field)),
                bounds.cpu(),
                type(q)(*(x.cpu() for x in q)),
            )

            def predict(mod):
                r = mod(*args)
                return (*r.positive, r.log_odds, r.script)

            row = []
            for x, y in zip(predict(net), predict(check), strict=True):
                assert torch.equal(x, y) and torch.isfinite(x).all()
                row.append(c.digest(x.numpy().tobytes()))
            rows.append(row)
    return rows


def main(arm, pin, *previous):
    assert __debug__
    if arm == "preflight":
        assert not previous
        return verify(pin)
    assert arm in s.ARMS
    pre = s.read("preflight", pin)
    assert pre["verified"]
    links = [s.path("preflight")]
    for code, digest in zip(s.ARMS[: s.ARMS.index(arm)], previous, strict=True):
        state = s.read(code, digest)
        assert state["verified"] and state["preflight"] == pin
        assert state["plan"] == pre["plan"] and state["initial"] == pre["initial"]
        for name in state["files"]:
            s.file(state, name)
        links.append(s.path(code))
    clock, b = s.begin(arm, *fit.dependencies(), *links, gpu=True)
    board = s.energy.energy()
    lessons, steps, cfg = fit.arrange(pre["course"])
    net = fit.initial(arm)
    assert (
        cfg == pre["plan"]
        and signature(net) == pre["initial"]
        and parameters(net) == pre["parameters"]
    )
    opt = fit.optimizer(net)
    model = arm + ".safetensors"
    trace = arm + "-updates.npy"
    assert not any((s.W / key).exists() for key in (model, trace))
    log = torch.empty((len(steps), 6), device="cuda")
    visits = [np.zeros(z.n, dtype=np.int32) for z in lessons]
    torch.cuda.synchronize()
    start = perf_counter()
    begin = count = 0
    for i, z in enumerate(steps):
        log[i] = fit.update(net, opt, lessons, z, i, len(steps))
        visits[z.part][z.batch.documents] += 1
        count += len(z.batch.documents)
        if not i or (i + 1) % 768 == 0 or i + 1 == len(steps):
            scan = check_costs(log[begin : i + 1])
            print(
                arm,
                i + 1,
                len(steps),
                round(perf_counter() - start, 1),
                round(float(scan[:, 0].sum() / count), 5),
                round(float(scan[:, 2].max()), 4),
                flush=True,
            )
            begin = i + 1
            count = 0
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    assert all(np.all(v == s.EPOCHS) for v in visits) and all(
        torch.isfinite(v).all() for v in net.parameters()
    )
    log = check_costs(log)
    terminal = signature(net)
    assert terminal != pre["initial"]
    net.eval().cpu()
    files = {
        trace: c.install(s.W / trace, lambda f: np.save(f, log, allow_pickle=False)),
        model: c.install(s.W / model, lambda f: f.write(save(net.state_dict()))),
    }
    check = fit.initial(arm, "cpu")
    check.load_state_dict(load_file(str(s.file(dict(files=files), model))), strict=True)
    assert signature(check) == terminal
    restored = reproduce(lessons, net, check.eval())
    reports = []
    lo = 0
    for n in cfg["steps"]:
        span = log[lo : lo + n]
        epoch = []
        for j, lesson in enumerate(lessons):
            chunk = span[np.array([z.part == j for z in steps[lo : lo + n]])]
            masses = chunk[:, 3:].sum(axis=0, dtype="f8") / lesson.n
            assert abs(masses.sum() - 1) < 1e-5
            epoch.append(
                dict(
                    batch_count=len(chunk),
                    mean_loss=float(chunk[:, 0].sum(dtype="f8") / lesson.n),
                    maximum=float(chunk[:, 1].max()),
                    peak_grad=float(chunk[:, 2].max()),
                    action_mass=masses.tolist(),
                )
            )
        reports.append(epoch)
        lo += n
    assert lo == len(steps)
    s.finish(
        arm,
        clock,
        b,
        board=board,
        preflight=pin,
        previous=previous,
        course=pre["course"],
        verified=True,
        plan=cfg,
        initial=pre["initial"],
        terminal=terminal,
        parameters=pre["parameters"],
        files=files,
        seconds=elapsed,
        presentations=[int(v.sum()) for v in visits],
        restored=restored,
        epochs=reports,
        trace=["total_loss", "max_loss", "gradient_norm", "quote", "number", "empty"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
