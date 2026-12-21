"""Fit linear spatial energies to actual word areas, independently of any writer score."""

from __future__ import annotations
from math import cos, pi, prod
import sys
import numpy as np
from safetensors.torch import save
import torch
import torch.nn.functional as F

from . import observations as obs, material, study as d
from .study import c, model as f

EPOCHS = 18
BATCH = 64
RATE = 0.004
L2 = 0.02
SEED = 1210410


def topology(hw, width):
    """Row-major neighbour indices, with a sentinel for padding."""
    h, w = hw
    cells = np.full((h + 2, w + 2), width, dtype=np.int32)
    cells[1:-1, 1:-1] = np.arange(h * w).reshape(h, w)
    z = np.full((width, 9), width, dtype=np.int32)
    z[: h * w] = np.lib.stride_tricks.sliding_window_view(cells, (3, 3)).reshape(-1, 9)
    return z


def padded(signal, valid, links):
    scores = signal[..., 0]
    if signal.size(-1) == 2:
        x = signal[..., 1]
        n = links.size(1)
        use = F.pad(x, (0, 1))
        mean = use.gather(1, links.long().flatten(1)).view_as(links).sum(-1) / (
            links != n
        ).sum(-1).clamp_min(1)
        scores = scores + (x - mean)
    return scores.masked_fill(~valid, -torch.inf)


def loss(logits, valid, labels):
    loglaw = F.log_softmax(logits, dim=1)
    return -(loglaw.masked_fill(~valid, 0) * labels).sum(-1)


def bank(scale, record, device):
    inputs = {r["id"]: r for r in material.roster(record["data"], "train")}
    events = list(
        c.consume(
            d.HOME / (d.label(scale, "observations") + ".jsonl.gz"), record["ledger"]
        )
    )
    file = c.check(obs.content(scale), record["contents"])
    assert len(inputs) == len(events) == record["count"] == d.TRAIN_COUNT
    dim = prod(f.HEADS[scale])
    raw = torch.zeros(
        len(events), 2, f.OVERVIEW, dim, device=device, dtype=torch.float16
    )
    goals = torch.zeros(len(events), f.OVERVIEW, dtype=torch.float32)
    lengths = []
    edges = []
    offset = 0
    mapped = np.memmap(file, dtype="<f2", mode="c")
    pos = []
    for i, e in enumerate(events):
        r = inputs.pop(e["id"])
        hw = tuple(e["hw"])
        assert (
            r["encoded"] == e["encoded"]
            and r["size"] == e["size"]
            and e["offset"] == offset * 2
        )
        assert f.grid(tuple(r["size"]), f.OVERVIEW) == hw
        n = prod(hw)
        goal = obs.target(hw, r["boxes"], r["size"])
        if c.digest(goal.tobytes()) != e["labels"]:
            raise ValueError("Target changed")
        goals[i, :n] = torch.from_numpy(goal.ravel())
        lengths.append(n)
        edges.append(topology(hw, f.OVERVIEW))
        pos.append((offset, n))
        offset += 2 * n * dim
    assert offset == mapped.size and not inputs
    valid = torch.tensor(lengths, device=device)[:, None] > torch.arange(
        f.OVERVIEW, device=device
    )
    for start in range(0, len(events), BATCH):
        z = np.zeros((BATCH, 2, f.OVERVIEW, dim), np.float16)
        for j, (loc, n) in enumerate(pos[start : start + BATCH]):
            z[j, :, :n] = mapped[loc : loc + 2 * n * dim].reshape(2, n, dim)
        raw[start : start + BATCH].copy_(torch.from_numpy(z))
    del mapped
    return raw, valid, torch.from_numpy(np.stack(edges)).to(device), goals.to(device)


def norm(values, valid):
    """RMS across pages after removing spatial constants. No transfer statistics."""
    sums = {}
    for i in range(0, len(values), BATCH):
        data = values[i : i + BATCH].float()
        m = valid[i : i + BATCH].unsqueeze(-1)
        n = m.sum(1)
        for name, u in (("after", data[:, 1]), ("change", data[:, 1] - data[:, 0])):
            avg = (u * m).sum(1) / n
            spread = (((u - avg[:, None, :]) * m).square().sum(1) / n).double().sum(0)
            sums[name] = sums.get(name, 0) + spread
    return {k: (v / len(values)).sqrt().clamp_min(0.1).float() for k, v in sums.items()}


def learn(mode, bank, scale):
    values, valid, links, labels = bank
    size = len(values)
    assert size % BATCH == 0
    updates = (size // BATCH) * EPOCHS
    theta = torch.nn.Parameter(
        torch.zeros(f.variables(mode), values.shape[-1], device=values.device)
    )
    opt = torch.optim.Adam([theta], lr=RATE, betas=(0.9, 0.99), eps=1e-8)
    order = torch.Generator().manual_seed(SEED)
    timeline = []
    step = 0
    for epoch in range(1, EPOCHS + 1):
        total = []
        for g in torch.randperm(size, generator=order).split(BATCH):
            indices = g.to(values.device)
            lr = RATE * (0.05 + 0.95 * (1 + cos(pi * step / (updates - 1))) / 2)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            scores = f.direct(values.index_select(0, indices), theta / scale, mode)
            present = valid[indices]
            logits = padded(scores, present, links[indices])
            cross = loss(logits, present, labels[indices]).mean()
            objective = cross + L2 * theta.square().sum() / 2
            objective.backward()
            total.append(cross.detach())
            opt.step()
            step += 1
        mean = float(torch.stack(total).mean())
        if not np.isfinite(mean):
            raise ArithmeticError("Nonfinite training")
        timeline.append(mean)
        print(mode, epoch, step, round(mean, 6), flush=True)
    assert step == updates
    coefficient = (theta.detach() / scale).contiguous()
    with torch.no_grad():
        summary = []
        for i in range(0, size, BATCH):
            sl = slice(i, i + BATCH)
            s = f.direct(values[sl], coefficient, mode)
            row = padded(s, valid[sl], links[sl])
            last = loss(row, valid[sl], labels[sl])
            on = (labels[sl].gather(1, row.argmax(-1, keepdim=True)) > 0).sum()
            summary.append(torch.stack((last.double().sum(), on)))
        total, touched = torch.stack(summary).sum(0).tolist()
    return coefficient.cpu(), dict(
        path=timeline,
        updates=step,
        count=coefficient.numel(),
        target_nats=total / size,
        top_on_training_phrase=int(touched),
        norm=theta.norm().item(),
        effective_norm=coefficient.norm().item(),
    )


def filename(scale):
    return d.WEIGHTS / (scale + ".safetensors")


def run(scale, pin):
    name = d.label(scale, "fit")
    tick = d.begin(name, cuda=True)
    record = d.read(d.label(scale, "observations"), pin)
    pins = d.bind()
    if not pins.items() <= record["bindings"].items():
        raise ValueError("Training input code changed")
    meta = {}
    stages = {}
    tables = {}
    with d.device(meta) as device:
        data = bank(scale, record, device)
        standard = norm(data[0], data[1])
        for mode in f.WEIGHTS:
            if mode not in f.ORDER[scale]:
                continue
            t = d.NOW()
            coeff, report = learn(
                mode, data, standard["after" if mode == "after" else "change"]
            )
            stages[mode] = report | dict(seconds=d.NOW() - t)
            tables[mode] = coeff
            print(
                mode,
                report["count"],
                report["target_nats"],
                report["top_on_training_phrase"],
                flush=True,
            )
    path = filename(scale)
    payload = save(tables)
    digest = c.install(path, lambda stream: stream.write(payload))
    d.publish(
        name,
        dict(
            observations=pin,
            data=record["data"],
            tables=digest,
            training=stages,
            state=meta,
            bytes=path.stat().st_size,
            seed=SEED,
            epochs=EPOCHS,
            batch=BATCH,
            l2=L2,
            rate=RATE,
        ),
        tick,
        pins,
        path,
        d.E / (d.label(scale, "observations") + ".json"),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
