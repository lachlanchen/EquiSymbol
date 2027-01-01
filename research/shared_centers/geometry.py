"""Measure the representable part of a dense gradient at fixed prototype addresses."""

import sys

from safetensors.torch import load_file
import torch

from research.open_reading import reader as p, study as base
from . import fit, study as s
from .study import c

PAPER = "9e17a6018cb3ee9ce0360acd6085645af7e36f7ac51420692ab38d9595c2a8a8"
KERNEL = "82ae4ce62bda905d9c382fac42ec2268a24b335301597855fcf97bbe5b556a16"


@torch.no_grad()
def measure(g, addresses, moved, actual, num):
    # One row per ordinary word, one address per four-channel group.
    n, blocks, width = g.shape
    assert n >= 2 and g.dtype == torch.float64 and len(moved) == n
    ix = addresses.long() + torch.arange(blocks, device=g.device) * num
    extent = blocks * num
    rows = g.reshape(-1, width)

    def gather(values, indices):
        return torch.zeros(extent, width, dtype=g.dtype, device=g.device).index_add_(
            0, indices.flatten(), values.reshape(-1, width)
        )

    def count(indices):
        return torch.bincount(indices.flatten(), minlength=extent).double()

    pop = count(ix)
    act = count(ix[moved])
    den = pop.clamp_min(1)
    total = gather(rows, ix)
    avg = total / den[:, None]
    discrepancy = (actual.double() - total).abs().max()
    scale = total.abs().max()
    assert discrepancy < 2e-5 * scale + 1e-7
    norm = rows.square().sum()
    assert norm > 0
    kept = (avg.square().sum(-1) * pop).sum()
    cap = (gather(rows.square(), ix).sum(-1) * (act / den)).sum()
    missing = (rows - avg.index_select(0, ix.flatten())).square().sum()
    projection = abs((kept + missing) / norm - 1)
    assert (
        projection < 1e-10 and kept <= cap + 1e-10 * norm and cap <= norm * (1 + 1e-10)
    )
    half = n // 2
    a = count(ix[:half])
    b = count(ix[half:])
    lo = gather(g[:half], ix[:half]) / a.clamp_min(1)[:, None]
    hi = gather(g[half:], ix[half:]) / b.clamp_min(1)[:, None]
    gain = (a * b / den * (lo - hi).square().sum(-1)).sum()

    def err(piece, values, keys):
        return (piece - values[keys]).square().sum()

    lost = err(g[:half], lo, ix[:half]) + err(g[half:], hi, ix[half:])
    split = (missing - lost - gain).abs() / norm
    assert split < 1e-10
    return dict(
        words=n,
        active=int(moved.sum()),
        used=int((pop > 0).sum()),
        mass=float(norm),
        retained=float(kept / norm),
        limit=float(cap / norm),
        split_gain=float(gain / norm),
        max_derivative_error=float(discrepancy),
        projection_error=float(projection),
        split_error=float(split),
    )


def probe(model, field, gold, n):
    capture = []

    def hook(m, x, value):
        value.retain_grad()
        capture.append(value)

    model.zero_grad(set_to_none=True)
    monitor = model.book.register_forward_hook(hook)
    try:
        logits = model(field)
        nll, pair, _ = p.opt.interaction.losses(logits, field.sizes, gold, n)
        loss = nll.mean() + p.opt.PAIR * pair.sum() / max(1, n)
        loss.backward()
    finally:
        monitor.remove()
    assert len(capture) == 1
    table = model.book
    idx = field.words.long().flatten()
    size = len(table.codes)
    active = torch.bincount(idx, minlength=size) > 0
    g = torch.zeros(size, 384, device="cuda", dtype=torch.float64)
    g.index_add_(0, idx, capture[0].grad.reshape(-1, 384).double())
    select = slice(p.SPECIAL, None)
    return dict(
        questions=len(gold),
        pairs=n,
        loss=float(loss.detach()),
        **measure(
            g[select].view(-1, 96, 4),
            table.codes[select],
            active[select],
            table.centers.grad,
            256,
        ),
    )


def main(pin):
    t, b = s.begin(
        "geometry",
        *fit.SOURCE,
        s.R / "geometry.py",
        c.check(s.path("shared"), pin),
        c.check(s.A / "projection.md", PAPER),
        c.check(s.A / "kernel.json", KERNEL),
        "research/formal/SharedCenters.lean",
        gpu=True,
    )
    board = s.energy.energy()
    torch.set_float32_matmul_precision("highest")
    doc = s.read("shared", pin)
    trials = p.Lessons(base.read("course", doc["course"]))
    assert trials.description == doc["schedule"]
    sample = [i for i, pack in enumerate(trials.plan) if len(pack.ids) == p.opt.BATCH][
        :16
    ]
    assert len(sample) == 16
    results = {}
    for stage, file in [("initial", fit.START), ("terminal", doc["weights"])]:
        net = fit.blank("shared", 32768)
        net.load_state_dict(load_file(s.file(doc, file)), strict=True)
        assert p.code(net) == doc[stage]
        net.eval().cuda()
        cases = [dict(index=i, **probe(net, *trials[i])) for i in sample]
        results[stage] = dict(
            ledger=cases,
            means={
                k: sum(a[k] for a in cases) / len(cases)
                for k in ("retained", "limit", "split_gain", "active")
            },
            maxima={
                k: max(a[k] for a in cases)
                for k in ("projection_error", "split_error", "max_derivative_error")
            },
        )
        print(stage, results[stage]["means"], flush=True)
    s.finish("geometry", t, b, board=board, fit=pin, indices=sample, results=results)


if __name__ == "__main__":
    main(*sys.argv[1:])
