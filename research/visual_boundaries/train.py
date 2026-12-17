"""Fit a class-free detector on illustrated lines without article labels."""

from __future__ import annotations
from copy import deepcopy
import math
from time import perf_counter
import sys

from safetensors.torch import save_file
import numpy as np
import torch
from torch.nn import functional as F

from equisymbol import visual_boundaries as vb
from research.glyph_law.inputs import bounds
from research.question_change import paths as d
from research.stream_legend import sha
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.visual_support.train import measured
from . import drawings as a, material as m

OUT = a.PUBLIC / "fit.json"
STATE = a.LOCAL / "weights.safetensors"
BATCH = 128
PASSES = 16
STEPS = m.FIT // BATCH * PASSES
WARMUP = 512


def loss(net, x, y):
    """Each valid interval negotiates only the two exterior cuts."""
    z = net(x)
    dev = z.device
    b, _, w = z.shape
    centers = z[:, 0]
    left, right, lo, hi = y.long().unbind(-1)
    anchor = (left + right) // 2
    active = left >= 0
    positions = torch.arange(w, device=dev)
    err = torch.where(active[:, :, None], (positions - anchor[:, :, None]).abs(), w).amin(1)
    mask = err == 0
    nearby = -torch.expm1(err.float().square() * (-0.5 / (1.5**2)))
    score = torch.where(mask, -centers, centers)
    weakness = score.sigmoid()
    focal = (weakness.square() * F.softplus(score)) * torch.where(mask, 1.0, nearby.pow(4))
    classification = focal.sum() / active.sum().clamp_min(1)
    # Only supervised sites need the side objective. Pad unused labels so
    # the same batched kernel works for a row with no centers.
    at = anchor[:, :, None] + torch.arange(-2, 3, device=dev)
    valid = active[:, :, None] & (at >= left[:, :, None]) & (at <= right[:, :, None])
    samples = z.permute(0, 2, 1)[torch.arange(b, device=dev)[:, None, None], at.clamp(0, w - 1), 1:]
    sides = samples.reshape(*at.shape, 2, vb.BINS)
    dist = torch.arange(vb.BINS, device=dev)
    loc = at[..., None, None] + torch.stack((-dist, dist))
    first = torch.stack((lo, right), dim=-1)[:, :, None, :, None]
    last = torch.stack((left, hi), dim=-1)[:, :, None, :, None]
    legal = ((loc >= first) & (loc <= last)) | ~valid[..., None, None]
    costs = sides.logsumexp(-1) - sides.masked_fill(~legal, -torch.inf).logsumexp(-1)
    cost = (costs * valid[..., None]).sum() / valid.sum().clamp_min(1)
    return classification, cost


def learning_rate(step):
    if step <= WARMUP:
        return 0.002 * step / WARMUP
    return 0.0001 + 0.00095 * (1 + math.cos(math.pi * (step - WARMUP) / (STEPS - WARMUP)))


def threshold(plain):
    a = np.asarray(plain, dtype=np.float64)
    if not np.isfinite(a).all() or not ((a >= 0) & (a <= 1)).all():
        raise ValueError("Invalid calibration")
    for pct in range(20, 102):
        val = pct / 100
        if int(np.sum(a >= val)) <= 1:
            return val
    raise RuntimeError("Unreachable threshold")


@torch.inference_mode()
def calibrate(net, x, y):
    p = []
    for v in x.split(BATCH):
        p.append(vb.peaks(net(v)).cpu())
    peaks = torch.cat(p).numpy()
    if not np.isfinite(peaks).all():
        raise ValueError("Nonfinite peaks")
    records = y.cpu().numpy()
    plain = records[:, 0, 0] < 0
    assert plain.sum() == 4096
    fp = peaks[plain]
    level = threshold(fp)
    n = good = attained = 0
    for row, spans in zip(peaks, records, strict=True):
        indices = set(np.flatnonzero(row >= level))
        n += len(indices)
        for left, right, _, _ in spans:
            if left < 0:
                continue
            center = int(left + right) // 2
            options = [j for j in indices if abs(j - center) <= 2]
            if options:
                good += 1
                indices.remove(min(options, key=lambda j: (abs(j - center), j)))
            attained += 1
    assert attained == 10240
    return dict(
        threshold=level,
        ordinary=int(plain.sum()),
        plain_peaks=int((fp >= level).sum()),
        all_peaks=n,
        within_two=good,
        drawn=attained,
        curve={str(i): int((fp >= i / 100).sum()) for i in range(20, 102)},
    )


def binding(pin):
    z = d.read(m.OUT, pin)
    r = z["bindings"]
    assert r == m.binding(r["test"]) and z["seed"] == m.SEED
    return dict(
        corpus=pin,
        weights_rule=m.RULE,
        script=sha(__file__),
        network=sha(vb.__file__),
        sources=r["test"],
        code={
            k: sha(k)
            for k in (
                "research/stream_runtime.py",
                "research/visual_support/train.py",
                "research/train_stream_corpus.py",
            )
        },
    )


def restore(pin, device="cpu"):
    document = d.read(OUT, pin)
    if document["bindings"] != binding(document["bindings"]["corpus"]):
        raise ValueError("Changed requirements")
    net = vb.Boundaries.restore(STATE, document["weights"], device)
    sz = sum(p.numel() for p in net.parameters())
    assert sz == document["parameters"] and document["steps"] == STEPS
    return net, document["calibration"]["threshold"]


def main(pin):
    start = perf_counter()
    root = bounds(20, True)
    if OUT.exists() or STATE.exists():
        raise FileExistsError("Preserve last fit")
    lock = binding(pin)
    course = d.read(m.OUT, pin)
    d.check(m.LINES, course["lines"])
    d.check(m.RANGES, course["labels"])
    assert m.FIT % (2 * BATCH) == 0
    with job(0.73) as worker:
        begin = energy(worker.gpus)
        torch.manual_seed(m.SEED)
        device = worker.device
        # One copy of the byte course. No file access in the update loop.
        x = torch.from_numpy(np.load(m.LINES, mmap_mode="c", allow_pickle=False)).to(device)
        y = torch.from_numpy(np.load(m.RANGES, allow_pickle=False)).to(device)
        assert x.shape == (m.FIT + m.VAL, 32, m.W) and y.shape == (len(x), 4, 4)
        net = vb.Boundaries().to(device)
        avg = deepcopy(net).eval().requires_grad_(False)
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01, fused=True)
        schedule = torch.Generator(device=device).manual_seed(m.SEED)
        track = []
        count = 0
        for epoch in range(PASSES):
            net.train()
            mark = perf_counter()
            row = torch.zeros(3, dtype=torch.float64, device=device)
            high = torch.zeros((), device=device)
            for indices in torch.randperm(m.FIT, device=device, generator=schedule).split(BATCH):
                count += 1
                u, v = x.index_select(0, indices), y.index_select(0, indices)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    first, second = loss(net, u, v)
                    obj = first + second
                obj.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=2.0, foreach=True)
                opt.param_groups[0]["lr"] = learning_rate(count)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(
                        list(avg.parameters()), list(net.parameters()), max(0.005, 1.0 / count)
                    )
                    row += torch.stack([first.detach(), second.detach(), norm])
                    high = torch.maximum(high, norm)
            assert torch.isfinite(row).all() and torch.isfinite(high)
            a1, a2, ag = (row * (BATCH / m.FIT)).tolist()
            track.append(
                dict(
                    pass_number=epoch + 1,
                    steps=count,
                    center=a1,
                    boundaries=a2,
                    grad=ag,
                    peak_norm=float(high),
                    seconds=perf_counter() - mark,
                )
            )
            print(
                epoch + 1,
                count,
                round(a1, 5),
                round(a2, 5),
                round(perf_counter() - start, 1),
                flush=True,
            )
        assert count == STEPS
        # Recompute BN's sufficient statistics for the final averaged weights, with
        # one equal weight per training minibatch. Never touch the calibration split.
        avg.train()
        for mod in avg.modules():
            if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                mod.reset_running_stats()
                mod.momentum = None
        with torch.no_grad():
            for rows in x[: m.FIT].split(BATCH):
                avg(rows)
        avg.eval()
        calibration = calibrate(avg, x[m.FIT :], y[m.FIT :])
        weights = {k: v.detach().cpu().contiguous() for k, v in avg.state_dict().items()}
        assert all(torch.isfinite(x).all() for x in weights.values())
        stage = STATE.with_suffix(".part")
        save_file(weights, str(stage))
        digest = sha(stage)
        frozen = vb.Boundaries.restore(stage, digest, device)
        assert calibration == calibrate(frozen, x[m.FIT :], y[m.FIT :])
        stage.replace(STATE)
        perf = measured(root, start, worker, begin)
        assert perf["allocated"] <= 19 * 2**30
        d.save(
            OUT,
            dict(
                bindings=lock,
                steps=count,
                batch=BATCH,
                passes=PASSES,
                weights=digest,
                bytes=STATE.stat().st_size,
                parameters=sum(p.numel() for p in avg.parameters()),
                training=track,
                calibration=calibration,
                cost=perf,
            ),
        )
        print("threshold", calibration["threshold"], calibration["within_two"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
