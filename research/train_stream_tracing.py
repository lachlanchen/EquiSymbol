"""Fit a one-board, label-free pixel writer on historical ink."""

from __future__ import annotations
from copy import deepcopy
from hashlib import sha256
import sys
import time
import os
import math

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from radial.stream_tracing import Brush, Tracer, SIZE
from research.stream_runtime import job
from research.stream_bone_pairs import (
    LOCAL,
    PUBLIC,
    CARD,
    PLAN,
    VIEWS,
    panel,
    take,
    arrays,
    partition,
    sha,
    write,
    verify,
    cpu,
    receipt,
)

ADMIT = PUBLIC / "check.json"
FIT = PUBLIC / "fit.json"
WEIGHTS = LOCAL / "brush.safetensors"
SEED = 20261228
STEPS = 16384
BATCH = 128
CUTS = tuple(i / 100 for i in range(15, 76, 5))
QUANT = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)


def bindings():
    return {
        k: sha(k)
        for k in (
            "radial/stream_tracing.py",
            "research/stream_bone_pairs.py",
            "research/train_stream_tracing.py",
            "research/stream_runtime.py",
            "radial/stream_folio.py",
        )
    }


def order(n):
    return np.random.Generator(np.random.PCG64(SEED)).integers(0, n, size=(STEPS, BATCH), dtype=np.int64)


def load(pin, part, db):
    if part not in ("train", "dev"):
        raise ValueError("Only training-side data")
    roster = panel(pin, part)
    photos, targets = (take(db[name], roster, name) for name in VIEWS)
    return photos, targets == 0, partition(roster)


def macro(weights, groups):
    return float(np.mean([weights[g].mean() for g in groups]))


def dice(proposed, target):
    if proposed.shape != target.shape or proposed.dtype != np.bool_ or target.dtype != np.bool_:
        raise ValueError("Expected masks")
    a = proposed.sum((1, 2))
    b = target.sum((1, 2))
    c = (proposed & target).sum((1, 2))
    assert b.min() > 0
    return 2.0 * c / (a + b)


def methods():
    for s in ("gray", "sigma3", "sigma7"):
        for q in (None, *QUANT):
            for flip in (False, True):
                if q is None and s != "gray":
                    continue
                yield dict(plane=s, q=q, flip=flip)


def select_field(x, name):
    if name == "gray":
        return x
    if name not in ("sigma3", "sigma7"):
        raise ValueError(name)
    p = x.astype("f4")
    blurred = np.stack([cv2.GaussianBlur(i, (0, 0), int(name[-1])) for i in p])
    return np.maximum(p - blurred, 0)


def threshold(p, q, flip):
    if q is None:
        d = np.stack([cv2.threshold(k, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1] for k in p])
        a = d != 0
    else:
        value = np.quantile(p, q, axis=(1, 2), keepdims=True)
        a = p > value
    return ~a if flip else a


def conventional(x, goal, sets):
    trials = []
    last = None
    for s in methods():
        if last != s["plane"]:
            last = s["plane"]
            plane = select_field(x, last)
        b = threshold(plane, s["q"], s["flip"])
        trials.append(dict(**s, dice=macro(dice(b, goal), sets)))
    return trials, max(trials, key=lambda z: z["dice"])


def chart(positions):
    return sha256(positions.astype("<i8", copy=False).tobytes()).hexdigest()


def jitter(x, y, rng):
    device = x.device
    b = len(x)
    u = torch.rand(14, b, 1, 1, generator=rng, device=device)
    z = 2 * (torch.arange(SIZE, device=device) + 0.5) / SIZE - 1
    col = z[None, None, :]
    row = z[None, :, None]
    s = 0.96 + u[0] * 0.08
    angle = (u[1] - 0.5) * 0.13
    a = col * s + row * angle + 0.085 * (u[2] - 0.5)
    c = row * s - col * angle + 0.085 * (u[3] - 0.5)
    plane = torch.stack((a, c), -1)
    pair = torch.stack([x.float() / 255, y.float()], dim=1)
    source, t = F.grid_sample(
        pair, plane, mode="bilinear", padding_mode="border", align_corners=False
    ).unbind(1)
    # No erasures or random letters. Photometric changes belong to the photograph.
    amount = 0.27 * (u[9] ** 2)
    source = source.lerp(F.avg_pool2d(source[:, None], 3, 1, 1, count_include_pad=False)[:, 0], amount)
    source = source * (0.78 + 0.45 * u[4]) + 0.19 * (u[5] - 0.5)
    source = source + 0.10 * (col * (u[6] - 0.5) + row * (u[7] - 0.5))
    noise = torch.rand((b, SIZE, SIZE), device=device, generator=rng)
    source = source + (noise - 0.5) * u[8] ** 2 * 0.22
    return 255 * source.clamp_(0.0, 1.0), t


def objective(z, coarse, y):
    point = F.binary_cross_entropy_with_logits(z, y)
    low = F.binary_cross_entropy_with_logits(coarse, F.avg_pool2d(y[:, None], 4)[:, 0])
    p = z.sigmoid()
    a, b, c = [q.mean((1, 2)) for q in (p, y, p * y)]
    soft = (1 - (2 * c + 0.0001) / (a + b + 0.0001)).mean()
    size = (a - b).abs().mean()
    return point + 0.28 * soft + 0.45 * size + 0.22 * low


def lr(step):
    return 0.002 * min(1, step / 512) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / STEPS)))


def validate(model, x, y, sets, step):
    with torch.inference_mode():
        z = torch.cat([model(x[i : i + 128])[0] for i in range(0, len(x), 128)]).cpu().numpy()
    if not np.isfinite(z).all():
        raise ValueError("invalid development logits")
    table = [dict(cutoff=c, dice=macro(dice(z >= math.log(c / (1 - c)), y), sets)) for c in CUTS]
    best = max(table, key=lambda r: (r["dice"], -abs(round(100 * r["cutoff"]) - 50), -r["cutoff"]))
    return dict(step=step, table=table, **best)


def choose(rows):
    limit = max(r["dice"] for r in rows) - 0.002
    return next(i for i, r in enumerate(rows) if r["dice"] >= limit)


def check(pin):
    cg = cpu()
    t = time.perf_counter()
    if ADMIT.exists():
        raise FileExistsError(ADMIT)
    db = arrays()
    x, y, g = load(pin, "train", db)
    a, b, h = load(pin, "dev", db)
    fixed = bindings()
    ix = order(len(x))
    torch.manual_seed(SEED)
    net = Brush().to(memory_format=torch.channels_last)
    p, n = jitter(
        torch.from_numpy(x[:12]), torch.from_numpy(y[:12]), torch.Generator().manual_seed(SEED)
    )
    pred = net(p)
    obj = objective(*pred, n)
    obj.backward()
    assert all(v.grad is not None and v.grad.isfinite().all() for v in net.parameters())
    params = sum(q.numel() for q in net.parameters())
    assert params < 2_000_000 and len(np.unique(ix)) == len(x)
    tables, main = conventional(a, b, h)
    dev = dict(trials=tables, choice=main)
    assert bindings() == fixed and sha(CARD) == pin
    write(
        ADMIT,
        dict(
            source=pin,
            plan=PLAN,
            code=fixed,
            seed=SEED,
            parameters=params,
            train=len(x),
            train_bones=len(g),
            dev=len(a),
            dev_bones=len(h),
            schedule=chart(ix),
            thresholds=dev,
            gradient_check=float(obj.detach()),
            resources=receipt(cg, t),
        ),
    )
    print(sha(ADMIT), params, main, len(tables), receipt(cg, t))


def train(owner, pin):
    start = time.perf_counter()
    if FIT.exists() or WEIGHTS.exists():
        raise FileExistsError("Keep original visual fit")
    begin = verify(ADMIT, pin)
    assert begin["code"] == bindings() and begin["plan"] == PLAN
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    device = owner.device
    db = arrays()
    train_x, train_y, _ = load(begin["source"], "train", db)
    vx, vy, h = load(begin["source"], "dev", db)
    ix = order(len(train_x))
    assert chart(ix) == begin["schedule"] and len(train_x) == begin["train"]
    x, y, index, vx = (torch.from_numpy(a).to(device) for a in (train_x, train_y, ix, vx))
    net = Brush().to(device, memory_format=torch.channels_last).train()
    ema = deepcopy(net).eval().requires_grad_(False)
    statistics = [z for z in ema.state_dict().values() if z.dtype.is_floating_point]
    target = [z for z in net.state_dict().values() if z.dtype.is_floating_point]
    assert len(target) == len(statistics)
    rng = torch.Generator(device=device).manual_seed(SEED + 1)
    opt = torch.optim.AdamW(
        net.parameters(), lr=lr(1), betas=(0.9, 0.99), weight_decay=0.015, fused=True
    )
    clock = time.perf_counter()
    acc = torch.zeros(2, device=device)
    prev = 0
    log = []
    snapshots = []
    candidates = []
    for t, j in enumerate(index, 1):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = lr(t)
        p, n = jitter(x[j], y[j], rng)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, low = net(p)
        obj = objective(z, low, n)
        obj.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(statistics, target, max(0.012, 2 / (1 + t)))
        acc += torch.stack((obj.detach(), norm.detach()))
        if t % 256 == 0 or t in (1, 16, 64):
            stats = (acc / (t - prev)).tolist()
            prev = t
            acc.zero_()
            if not all(math.isfinite(z) for z in stats):
                raise ArithmeticError("Nonfinite loss or gradient")
            log.append(
                dict(
                    step=t, loss=stats[0], grad=stats[1], rate=lr(t), seconds=time.perf_counter() - clock
                )
            )
            print(
                t,
                round(stats[0], 5),
                round(stats[1], 4),
                round(time.perf_counter() - clock, 2),
                flush=True,
            )
        if t % (STEPS // 4) == 0:
            result = validate(ema, vx, vy, h, t)
            candidates.append(result)
            snapshots.append({k: v.detach().cpu().contiguous() for k, v in ema.state_dict().items()})
            print("dev", result["step"], result["cutoff"], result["dice"], flush=True)
    chosen = choose(candidates)
    save_file(snapshots[chosen], str(WEIGHTS))
    assert bindings() == begin["code"] and sha(ADMIT) == pin
    events = owner.usage()
    assert max(gpu["peak"] for gpu in events) < 16 * 2**30
    write(
        FIT,
        dict(
            input=pin,
            source=begin["source"],
            code=begin["code"],
            parameters=begin["parameters"],
            seed=SEED,
            updates=STEPS,
            images=int(ix.size),
            curve=log,
            validation=candidates,
            chosen=candidates[chosen],
            weights=sha(WEIGHTS),
            bytes=WEIGHTS.stat().st_size,
            devices=events,
            training=time.perf_counter() - clock,
            wall=time.perf_counter() - start,
            invocation=os.environ.get("INVOCATION_ID"),
        ),
    )
    print("closed", sha(FIT), chosen, events)
    net = Tracer.load(sha(FIT), device=device)
    assert validate(net.net, vx, vy, h, candidates[chosen]["step"]) == candidates[chosen]


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2])
    elif sys.argv[1] == "train":
        with job(fraction=0.64) as owner:
            train(owner, sys.argv[2])
    else:
        raise ValueError("choose check or train")
