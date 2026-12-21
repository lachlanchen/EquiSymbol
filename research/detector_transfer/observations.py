"""Two instruments with the same training budget, one of which saw this page."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from research import stream_runtime
from research.follow_ink import machine
from research.amount_reader import fit, teach
from equisymbol.visual_dialogue import amount_lens as m
from . import study as s, teachers, folds
from .study import c


def projection(geo):
    cx, cy, w, h, _ = geo.unbind(-1)
    ix = (cx * m.COLS).long().clamp(0, m.COLS - 1)
    iy = (cy * m.ROWS).long().clamp(0, m.ROWS - 1)
    valid = (cx > 0) & (cy > 0) & (cx < 1) & (cy < 1) & (w > 0) & (h > 0)
    return iy * m.COLS + ix, valid


def stats(known, novel, labels):
    """Floating point counterpart of the paired loss and winner tests."""
    u = known.double()
    v = novel.double()
    eye = torch.nn.functional.one_hot(labels, num_classes=m.D + 1).double()
    assert u.shape == v.shape == eye.shape and u.ndim == 2 and len(u) > 0
    for x in (u, v):
        assert (
            x.isfinite().all() and x.min() >= 0 and (x.sum(-1) - 1).abs().max() < 1e-5
        )

    def cost(x):
        return (x - eye).square().sum(-1)

    a, b = cost(u), cost(v)
    d = (v - u).square().sum(-1)
    signed = 2 * ((u - eye) * (v - u)).sum(-1)
    err = float((b - a - d - signed).abs().max())
    assert err < 1e-12
    one = u.argmax(-1)
    two = v.argmax(-1)
    first = u.topk(2).values
    top = (first[:, 0] - first[:, 1]).square()
    valid = top > 2 * d + 1.0e-12
    assert ((~valid) | (one == two)).all()
    assert (top[one != two] <= 2 * d[one != two] + 1e-12).all()
    assert (a[one != labels] >= 0.5 - 1.0e-12).all() and (
        b[two != labels] >= 0.5 - 1.0e-12
    ).all()
    amounts = dict(seen=a, fresh=b, movement=d, interaction=signed)
    return dict(
        n=len(u),
        seen_correct=int((one == labels).sum()),
        fresh_correct=int((two == labels).sum()),
        stable=int((one == two).sum()),
        certified=int(valid.sum()),
        certified_wrong=int((valid & (one != labels)).sum()),
        max_error=err,
        sums={k: float(z.sum()) for k, z in amounts.items()},
        means={k: float(z.mean()) for k, z in amounts.items()},
    )


@torch.no_grad()
def observe(net, ids, images, index):
    centres = []
    cues = []
    scores = []
    for i in ids.split(16):
        grid = net(fit.half(images.index_select(0, i)))
        p, a = m.pick(grid)
        field = grid.flatten(1, 2)[..., 6:]
        z = field.gather(1, index.index_select(0, i)[..., None].expand(-1, -1, m.D + 1))
        centres.append(p)
        cues.append(a)
        scores.append(z.softmax(-1))
    return tuple(map(torch.cat, (centres, cues, scores)))


def assemble(detectors, pages, rows, folder):
    owner = folds.assign(rows)
    g, tag = teach.index(rows, pages.device)
    index, valid = projection(g)
    evidence = {}
    notes = {}
    for arm in s.EXPOSURE:
        indices = []
        measurements = []
        ownership = [folds.teacher(n, arm) for n in owner]
        for k, net in enumerate(detectors):
            group = [i for i, n in enumerate(ownership) if n == k]
            training = set(folds.trainset(rows, owner, k))
            assert group and all((n in training) == (arm == "inside") for n in group)
            indices.extend(group)
            ids = torch.tensor(group, device=pages.device)
            measurements.append(observe(net, ids, pages, index))
        assert sorted(indices) == list(range(len(rows)))
        perm = torch.tensor(indices, device=pages.device).argsort()
        centres, attr, classes = [
            torch.cat(parts)[perm].cpu() for parts in zip(*measurements, strict=True)
        ]
        path = folder / (arm + ".npz")
        evidence[arm] = classes
        with path.open("xb") as f:
            np.savez(
                f,
                centres=centres.numpy(),
                attr=attr.numpy(),
                at_target=classes.numpy(),
                omitted=np.array(ownership, dtype=np.int8),
            )
        notes[arm] = dict(
            file=c.sha(path), ownership=s.signature(ownership), pages=len(rows)
        )
    y = tag.cpu()
    diagnostics = {}
    for k, base in (
        ("all", valid.cpu()),
        ("named", valid.cpu() & (y > 0)),
        ("others", valid.cpu() & (y == 0)),
    ):
        diagnostics[k] = stats(
            evidence["inside"][base], evidence["outside"][base], y[base]
        )
    return notes, diagnostics


def main(folds_pin, *pins):
    t = s.begin("observations", True)
    info, b = teachers.setup(folds_pin)
    b.update(s.bind(s.R / "observations.py"))
    detectors = []
    seen = {}
    seeds = set()
    for name, pin in zip(s.TEACHERS, pins, strict=True):
        model, rec, h = teachers.check(name, pin, folds_pin)
        k = str(s.TEACHERS.index(name))
        assert rec["inputs"]["exposure"] == info["split"][k]["fit_sha"]
        seeds.add(rec["init"])
        b.update(h)
        seen[name] = pin
        detectors.append(model)
    assert len(seeds) == 1 and len(set(pins)) == s.FOLDS
    if s.CACHE.exists():
        raise FileExistsError(s.CACHE)
    teachers.configure()
    with TemporaryDirectory(dir=s.W) as tmp:
        with stream_runtime.job(0.94) as job:
            assert job.gpus == (0,)
            start = machine.sample(0)
            pages, rows, h = teach.data(s.SOURCE, job.device)
            observed, stats_ = assemble(
                [
                    net.to(device=job.device, memory_format=torch.channels_last)
                    for net in detectors
                ],
                pages,
                rows,
                Path(tmp),
            )
            torch.cuda.synchronize()
            stop = machine.sample(0)
            gpu = job.usage()
        c.verify(b | h)
        Path(tmp).rename(s.CACHE)
    s.publish(
        "observations",
        t,
        b | h,
        gpu=gpu,
        folds=folds_pin,
        teachers=seen,
        observed=observed,
        diagnostic=stats_,
        energy=[start, stop],
        board_j=machine.consumed(start, stop),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
