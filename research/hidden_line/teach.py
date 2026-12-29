"""Private clean representations from each training page and its omitted detector."""

from time import perf_counter
import numpy as np
import torch
from safetensors.torch import load_file
from equisymbol.visual_dialogue import amount_lens as m
from research.amount_reader import teach as old, fit
from research.detector_transfer import train, teachers, emit
from research import stream_runtime
from research.follow_ink import machine

from . import study as t, geometry as g
from .study import c, prev


def inputs(device):
    data, b = prev.read("observations", t.OBS)
    x, rows, extra = old.data(prev.SOURCE, device)
    p, attr = train.view("outside", data, rows, device)
    assert len(rows) == 800 and len(x) == len(rows)
    return x, p, attr, rows, b | extra


@torch.no_grad()
def targets(images, p, attr, pin):
    net = m.Allocation().eval().requires_grad_(False)
    net.load_state_dict(
        load_file(c.check(prev.weight("assign-outside"), pin)), strict=True
    )
    net.to(images.device, memory_format=torch.channels_last)
    values = []
    diff = 0
    for i in range(0, len(images), 16):
        x = fit.norm(images[i : i + 16])
        where, att = p[i : i + 16], attr[i : i + 16]
        band = m.sample(x, m.window(where, band=True))
        v = g.hidden(net, g.content(net, band, where), where, att)
        baseline, _ = net(band, where, att)
        drift = (net.decide[1](v).transpose(1, 2) - baseline).abs().max()
        diff = max(diff, drift.item())
        values.append(g.relative(v[:, 1:]))
    assert diff <= 2e-6
    target = torch.cat(values)
    assert target.shape == (800, 24, 224) and target.isfinite().all()
    deviation = float((target.norm(dim=-1) - 1).abs().max())
    assert deviation < 2e-6
    return target.cpu().numpy(), dict(drift=diff, norm_error=deviation)


def main():
    tick, b = t.begin("target", t.R / "teach.py", prev.path("emit"), gpu=True)
    frozen, _ = prev.read("emit", t.BASE)
    pins, extra = emit.bind(frozen["fits"])
    teacher = pins["outside"]["assign"]
    teachers.configure()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with stream_runtime.job(t.FRACTION) as job:
        assert job.gpus == (0,)
        begin = machine.sample(0)
        images, p, a, _, bindings = inputs(job.device)
        tic = perf_counter()
        y, verify = targets(images, p, a, teacher)
        elapsed = perf_counter() - tic
        gpu = job.usage()
        end = machine.sample(0)
    c.install(t.W / t.REF, lambda file: np.save(file, y, allow_pickle=False))
    t.publish(
        "target",
        tick,
        b | bindings | extra,
        [t.REF],
        duration=elapsed,
        dimensions=y.shape,
        predecessor=t.BASE,
        observations=t.OBS,
        pins=pins["outside"],
        checks=verify,
        gpu=gpu,
        energy=[begin, end],
        board_j=machine.consumed(begin, end),
    )


if __name__ == "__main__":
    main()
