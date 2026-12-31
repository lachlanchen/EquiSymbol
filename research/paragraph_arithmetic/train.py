"""Fit the two matched readers. A fresh module verifies each saved tensor."""

import gc
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import load_file, save
import torch

from . import learning as fit, study as s, course
from .learning import original
from .study import c


def parameters(net):
    return dict(
        all=sum(x.numel() for x in net.parameters()),
        inherited=sum(x.numel() for x in net.base.parameters()),
        trained=sum(x.numel() for x in net.parameters() if x.requires_grad),
    )


def check_costs(log):
    values = log.cpu().numpy()
    assert (
        np.isfinite(values).all()
        and values[:, 1].max() < 1000
        and values[:, 0].min() > -0.01
    )
    return values


def admission(pin):
    clock, b = s.begin("preflight", *fit.dependencies(), gpu=True)
    board = s.energy.energy()
    assert __debug__
    classes, steps, cfg = fit.arrange(pin)
    print(cfg, flush=True)
    probes = fit.pilot(classes, steps)
    checks = {}
    for arm in s.ARMS:
        net = fit.initial(arm)
        before = original.signature(net)
        shape = parameters(net)
        if not checks:
            initial, params = before, shape
        assert (
            before == initial and params == shape and params["all"] == params["trained"]
        )
        opt = fit.optimizer(net)
        results = []
        largest = 0
        for z in probes:
            drift = fit.verify_law(net, classes, z)
            v = fit.update(net, opt, classes, z, len(steps) // 4, len(steps))
            check_costs(v[None])
            assert v[2] > 0
            impact = net.coordinate.weight.grad.abs().max().item()
            largest = max(largest, impact)
            results.append(
                dict(
                    size=len(z.documents),
                    windows=len(z.windows),
                    padded_positions=list(map(int, z.estimates)),
                    slots=z.slots,
                    gradient_coordinate=impact,
                    values=v.tolist(),
                    normalization=drift,
                )
            )
        assert original.signature(net) != initial
        assert (largest > 0) == (arm == "order")
        checks[arm] = results
        del net, opt
        gc.collect()
        torch.cuda.empty_cache()
    assert original.signature(fit.initial("places", "cpu")) == initial
    s.finish(
        "preflight",
        clock,
        b,
        board=board,
        verified=True,
        course=pin,
        plan=cfg,
        checks=checks,
        parameters=params,
        initial=initial,
    )


def restore(lesson, net, other):
    # Exact CPU comparison, keeping the same tensor layouts and no dropout.
    rows = []
    other.eval()
    net.eval().cpu()
    for i in (0, int(lesson.pages[:, 1].argmax())):
        (f, limits, idx), _ = lesson.packet(lesson.batch([i]))
        args = (
            type(f)(*(x.cpu() for x in f)),
            limits.cpu(),
            type(idx)(*(x.cpu() for x in idx)),
        )
        with torch.inference_mode():
            a = net(*args)
            b = other(*args)
            row = []
            for j, k in zip(a, b, strict=True):
                assert torch.equal(j, k) and torch.isfinite(j.exp()).all()
                row.append(c.digest(j.numpy().tobytes()))
            rows.append(row)
    return rows


def main(pin, arm, *previous):
    assert __debug__ and arm in s.ARMS
    pre = s.read("preflight", pin)
    assert pre["verified"]
    links = [s.path("preflight")]
    for name, digest in zip(s.ARMS[: s.ARMS.index(arm)], previous, strict=True):
        other = s.read(name, digest)
        assert other["verified"] and other["initial"] == pre["initial"]
        assert other["plan"] == pre["plan"] and other["preflight"] == pin
        for k in other["files"]:
            s.file(other, k)
        links.append(s.path(name))
    clock, bind = s.begin(arm, *fit.dependencies(), *links, gpu=True)
    board = s.energy.energy()
    lesson, steps, cfg = fit.arrange(pre["course"])
    assert cfg == pre["plan"]
    net = fit.initial(arm)
    assert (
        original.signature(net) == pre["initial"]
        and parameters(net) == pre["parameters"]
    )
    opt = fit.optimizer(net)
    name = arm + ".safetensors"
    trace = arm + "-loss.npy"
    assert not any((s.W / k).exists() for k in (name, trace))
    log = torch.empty((len(steps), 5), device="cuda")
    visits = np.zeros(lesson.n, dtype="i4")
    torch.cuda.synchronize()
    start = perf_counter()
    begin = count = 0
    for i, z in enumerate(steps):
        log[i] = fit.update(net, opt, lesson, z, i, len(steps))
        visits[z.documents] += 1
        count += len(z.documents)
        if not i or (i + 1) % 512 == 0 or i + 1 == len(steps):
            v = check_costs(log[begin : i + 1])
            print(
                arm,
                i + 1,
                len(steps),
                round(perf_counter() - start, 2),
                round(float(v[:, 0].sum() / count), 5),
                round(float(v[:, 2].max()), 4),
                flush=True,
            )
            begin = i + 1
            count = 0
    torch.cuda.synchronize()
    duration = perf_counter() - start
    assert np.all(visits == course.EPOCHS) and all(
        torch.isfinite(x).all() for x in net.parameters()
    )
    table = check_costs(log)
    terminal = original.signature(net)
    assert terminal != pre["initial"]
    net.eval().cpu()
    files = {
        trace: c.install(s.W / trace, lambda f: np.save(f, table, allow_pickle=False)),
        name: c.install(s.W / name, lambda f: f.write(save(net.state_dict()))),
    }
    check = fit.initial(arm, "cpu")
    check.load_state_dict(load_file(str(s.file(dict(files=files), name))), strict=True)
    assert original.signature(check) == terminal
    restored = restore(lesson, net, check)
    reports = []
    lo = 0
    for length in cfg["steps"]:
        chunk = table[lo : lo + length]
        reports.append(
            dict(
                mean_loss=float(chunk[:, 0].sum(dtype="f8") / lesson.n),
                max_loss=float(chunk[:, 1].max()),
                gradient_peak=float(chunk[:, 2].max()),
                quoted_mass=float(chunk[:, 3].sum(dtype="f8") / lesson.n),
                binary_mass=float(chunk[:, 4].sum(dtype="f8") / lesson.n),
            )
        )
        lo += length
    assert lo == len(steps)
    s.finish(
        arm,
        clock,
        bind,
        board=board,
        verified=True,
        preflight=pin,
        course=pre["course"],
        previous=list(previous),
        files=files,
        initial=pre["initial"],
        terminal=terminal,
        plan=cfg,
        parameters=pre["parameters"],
        restored=restored,
        trace=["total_loss", "max_loss", "norm", "quote", "pair"],
        seconds=duration,
        presentations=int(visits.sum()),
        epochs=reports,
    )


if __name__ == "__main__":
    if len(sys.argv) == 2:
        admission(sys.argv[1])
    else:
        main(*sys.argv[1:])
