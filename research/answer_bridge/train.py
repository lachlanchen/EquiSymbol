"""Discard pilot updates. Restore the same reader before both full runs."""

import gc
import sys
from time import perf_counter
import numpy as np
from safetensors.torch import save, load_file
import torch

from research.answer_address.restore import reproduce
from research.answer_address.train import parameters, signature, check_costs
from . import learning as learn, study as s
from .study import c


def preflight(pin):
    tick, b = s.begin("preflight", *learn.dependencies(), gpu=True)
    board = s.energy.energy()
    lessons, steps, info = learn.schedule(pin)
    print(info, flush=True)
    pilots = list(learn.probes(lessons, steps))
    trials = {}
    for arm in s.FITS:
        net = learn.initial()
        opt = learn.optimizer(net)
        before = signature(net)
        if not trials:
            initial, shape = before, parameters(net)
        assert parameters(net) == shape and initial == before
        assert shape["trained"] == shape["all"]
        log = []
        for z in pilots:
            drift = learn.prior.check(net, lessons, z)
            gap = learn.inspect(net, lessons, z) if z.part == 5 else None
            stats = learn.update(arm, net, opt, lessons, z, len(steps) // 4, len(steps))
            check_costs(stats[None])
            assert stats[2] > 0
            log.append(
                dict(
                    part=z.part,
                    n=len(z.batch.documents),
                    max_error=drift,
                    comparison=gap,
                    step=stats.tolist(),
                )
            )
        assert signature(net) != initial
        trials[arm] = log
        del opt, net
        gc.collect()
        torch.cuda.empty_cache()
    assert signature(learn.initial("cpu")) == initial
    s.finish(
        "preflight",
        tick,
        b,
        board=board,
        course=pin,
        plan=info,
        initial=initial,
        checks=trials,
        parameters=shape,
        verified=True,
    )


def main(arm, pin, *previous):
    if arm == "preflight":
        assert not previous
        return preflight(pin)
    assert arm in s.FITS
    tick, b = s.begin(
        arm,
        *learn.dependencies(),
        s.path("preflight"),
        *[s.path(k) for k in s.FITS[: s.FITS.index(arm)]],
        gpu=True,
    )
    board = s.energy.energy()
    pilot = s.read("preflight", pin)
    for k, h in zip(s.FITS[: s.FITS.index(arm)], previous, strict=True):
        parent = s.read(k, h)
        assert (
            parent["verified"]
            and parent["preflight"] == pin
            and parent["plan"] == pilot["plan"]
        )
        for f in parent["files"]:
            s.file(parent, f)
    assert pilot["verified"]
    lessons, steps, info = learn.schedule(pilot["course"])
    net = learn.initial()
    assert info == pilot["plan"] and signature(net) == pilot["initial"]
    assert parameters(net) == pilot["parameters"]
    opt = learn.optimizer(net)
    log = torch.empty((len(steps), 6), device="cuda")
    visits = [np.zeros(x.n, dtype=np.int32) for x in lessons]
    trace = arm + "-updates.npy"
    model = arm + ".safetensors"
    stamp = arm + "-batches.bin"
    assert all(not (s.W / k).exists() for k in [trace, model, stamp])
    files = {stamp: c.install(s.W / stamp, lambda f: write_order(f, steps))}
    assert files[stamp] == info["digest"]
    torch.cuda.synchronize()
    start = perf_counter()
    count = at = 0
    for i, z in enumerate(steps):
        log[i] = learn.update(arm, net, opt, lessons, z, i, len(steps))
        visits[z.part][z.batch.documents] += 1
        count += len(z.batch.documents)
        if not i or (i + 1) % 384 == 0 or i + 1 == len(steps):
            stats = check_costs(log[at : i + 1])
            print(
                arm,
                i + 1,
                len(steps),
                round(perf_counter() - start, 2),
                round(float(stats[:, 0].sum()) / count, 5),
                round(float(stats[:, 2].max()), 4),
                flush=True,
            )
            at = i + 1
            count = 0
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    assert all((row == s.EPOCHS).all() for row in visits[4:])
    assert all((row <= 1).all() for row in (visits[0], visits[1], visits[3]))
    assert all(torch.isfinite(x).all() for x in net.parameters())
    assert [int(x.sum()) for x in visits] == info["presented"]
    store = check_costs(log)
    net.eval().cpu()
    terminal = signature(net)
    assert terminal != pilot["initial"]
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
        prob = part[:, 3:].sum(0, dtype="f8") / n
        assert abs(prob.sum() - 1) < 1e-5
        report.append(
            dict(
                updates=len(part),
                mean_loss=float(part[:, 0].sum(dtype="f8") / n),
                max_loss=float(part[:, 1].max()),
                action_mass=prob.tolist(),
            )
        )
    s.finish(
        arm,
        tick,
        b,
        board=board,
        course=pilot["course"],
        preflight=pin,
        previous=list(previous),
        parameters=parameters(net),
        initial=pilot["initial"],
        terminal=terminal,
        plan=info,
        seconds=elapsed,
        files=files,
        visits=[int(x.sum()) for x in visits],
        training=report,
        restored=replay,
        trace=["total_loss", "max_loss", "grad_norm", "quote", "number", "empty"],
        verified=True,
    )


def write_order(f, steps):
    for step in steps:
        f.write(step.stamp())


if __name__ == "__main__":
    main(*sys.argv[1:])
