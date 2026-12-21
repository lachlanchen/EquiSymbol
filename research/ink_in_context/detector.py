"""Fit a column and boundary detector from genuine train-only handwriting edits."""

from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
import math
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from safetensors.torch import save
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from equisymbol.visual_dialogue import ink_slots as layer
from research.follow_ink import machine
from research.stream_runtime import job
from . import compose
from .study import c, E, R, M, MODEL, SEED, admission, publish

WIDTH = 160
EPOCHS = 20
BATCH = 128


def windows(ink, locations, rng, stats):
    """Match by intersection. Keep controls even when no whole-column match exists."""
    cuts = list(layer.lines(ink))
    if not cuts:
        raise ValueError("Training page has no printed lines")
    desired = defaultdict(list)
    for record in locations:
        x, y, r, b = record["rect"]
        assert compose.press.signature(ink[y:b, x:r]) == record["key"]
        i = max(
            range(len(cuts)), key=lambda j: min(cuts[j].bottom, b) - max(cuts[j].top, y)
        )
        g = cuts[i]
        stats["drawings"] += 1
        if not g.top <= y < b <= g.bottom:
            stats["crossed_band"] += 1
        active = ink[g.top : g.bottom].any(0)
        if (x > 0 and active[x - 1]) or (r < len(active) and active[r]):
            stats["touch"] += 1
        desired[i].append((x, r))
    labels = {}
    for i, s in desired.items():
        m = np.zeros((3, ink.shape[1]), np.uint8)
        for left, r in s:
            m[0, left:r] = 1
            m[1, left] = 1
            m[2, r - 1] = 1
        labels[i] = m
    blank = np.zeros((3, ink.shape[1]), np.uint8)
    for k, s in desired.items():
        for left, r in s:
            for j in (0, 1):
                if j:
                    i = int(rng.integers(len(cuts)))
                    x = int(rng.integers(0, ink.shape[1] - WIDTH + 1))
                else:
                    i = k
                    x = int(
                        np.clip(
                            (left + r) // 2 - rng.integers(40, 121),
                            0,
                            ink.shape[1] - WIDTH,
                        )
                    )
                yield (
                    cuts[i].pixels[:, x : x + WIDTH],
                    labels.get(i, blank)[:, x : x + WIDTH],
                )


def training(pin):
    rng = np.random.default_rng(SEED)
    rows = compose.serving(pin, "teaching")
    n = 2 * sum(len(t["locations"]) for t in rows)
    data = np.empty((n, layer.HEIGHT, WIDTH), np.uint8)
    labels = np.empty((n, 3, WIDTH), np.uint8)
    used = 0
    stats = Counter()
    with compose.archive(pin, "course.zip") as z:
        for j, v in enumerate(rows):
            ink = compose.ink(compose.get(z, v["image"]))
            for x, y in windows(ink, v["locations"], rng, stats):
                data[used] = x
                labels[used] = y
                used += 1
            if (j + 1) % 1000 == 0:
                print("windows", j + 1, used, flush=True)
    assert n == used
    return (
        data,
        labels,
        dict(
            stats, windows=n, plots=len(rows), support=labels.sum(axis=(0, 2)).tolist()
        ),
    )


def loss(logits, y):
    # Rebalance the two sparse edge channels, without changing the coverage prior.
    scale = y.new_tensor([1.0, 10.0, 10.0]).view(1, 3, 1)
    return binary_cross_entropy_with_logits(logits, y, pos_weight=scale)


def fit(data, labels, device):
    n = len(data)
    model = layer.LineNet().to(device)
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    x = torch.from_numpy(data).to(device)
    y = torch.from_numpy(labels).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01, fused=True)
    steps = 0
    log = []
    total = EPOCHS * math.ceil(n / BATCH)
    tic = machine.now()
    for e in range(EPOCHS):
        model.train()
        errs = []
        for ids in torch.randperm(n, device=device).split(BATCH):
            steps += 1
            rate = 0.0011 + 0.0009 * math.cos(math.pi * steps / total)
            opt.param_groups[0]["lr"] = rate
            z = model(x[ids])
            v = loss(z, y[ids].float())
            opt.zero_grad(set_to_none=True)
            v.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            errs.append(v.detach() * len(ids))
        log.append(
            dict(
                epoch=e + 1,
                loss=float(torch.stack(errs).sum() / n),
                rate=rate,
                steps=steps,
                wall_s=machine.now() - tic,
            )
        )
        print(
            e + 1,
            steps,
            round(log[-1]["loss"], 7),
            round(log[-1]["wall_s"], 2),
            flush=True,
        )
    assert steps == total
    return model.eval().cpu(), log


def main(source, method):
    tick = admission("detector", 20)
    c.check(E / "method.md", method)
    if MODEL.exists():
        raise FileExistsError(MODEL)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    begin = perf_counter()
    data, labels, stats = training(source)
    load_s = perf_counter() - begin
    with job(0.78) as owner:
        assert len(owner.gpus) == 1
        torch.manual_seed(SEED)
        start = machine.sample(owner.gpus[0])
        model, history = fit(data, labels, owner.device)
        finish = machine.sample(owner.gpus[0])
        peak = torch.cuda.max_memory_allocated()
        if peak > 19 << 30:
            raise MemoryError("Limit")
        name = torch.cuda.get_device_name()
    sites = sum(w.numel() for w in model.parameters())
    state = save(model.state_dict())
    assert all(x.isfinite().all() for x in model.state_dict().values())
    MODEL.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=MODEL.parent) as stage:
        base = Path(stage) / "eye"
        base.mkdir()
        (base / "lines.safetensors").write_bytes(state)
        stub = dict(
            parameters=sites,
            seed=SEED,
            epochs=EPOCHS,
            batch=BATCH,
            source=source,
            method=method,
            state=c.digest(state),
            bytes=len(state),
        )
        signature = c.save(base / "detector.json", stub)
        frozen = layer.LineNet.restore(base, signature)
        with torch.inference_mode():
            x = torch.from_numpy(data[:16])
            torch.testing.assert_close(frozen(x), model(x), rtol=0, atol=0)
        base.rename(MODEL)
    publish(
        "detector",
        dict(
            **stub,
            signature=signature,
            data=stats,
            log=history,
            preparation_s=load_s,
            gpu=name,
            peak=peak,
            before=start,
            after=finish,
        ),
        tick,
        E / "sources.json",
        E / "method.md",
        R / "detector.py",
        R / "compose.py",
        M / "ink_slots.py",
        MODEL / "detector.json",
        MODEL / "lines.safetensors",
        "research/stream_runtime.py",
        "research/follow_ink/machine.py",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
