"""Learn from a second writing tradition with and without a visual teacher."""

from __future__ import annotations
from copy import deepcopy
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from radial.stream_atlas import features
from research.stream_practice import (
    assets,
    enroll,
    STROKE,
    STEPS,
    ARMS,
    BATCH,
    SOURCE,
    OUTPUT,
    LOCAL,
    same,
)
from research.stream_practice_teacher import BANK, RESULT
from research.train_stream_interleaved import load_reader
from research.stream_runtime import job
from research.stream_foreign_features import resources
from research.stream_atlas_training import frames, augment, loss
from research.stream_legend import read, write, sha

FIT = OUTPUT / "fit.json"
DRAWS = OUTPUT / "training.json"
STATES = LOCAL / "practice"
SEED = 724021


def schedule(h, labels, steps=STEPS):
    """Same first 32 classes, quarter turns and sampling randomness in all three arms."""
    n = h["partition"]
    ordered = np.argsort(labels, kind="stable")
    counts = np.bincount(labels)
    starts = np.cumsum(counts) - counts
    if n < 128 or not np.all(counts) or len(counts) < n + 96:
        raise ValueError("Require distinct candidates")
    rng = np.random.default_rng(SEED)
    anchor = np.stack([rng.choice(n, 128, replace=False) for _ in range(steps)])
    mixed = anchor.copy()
    mixed[:, 32:] = n + np.stack([rng.choice(len(counts) - n, 96, replace=False) for _ in range(steps)])
    a, b = rng.random((2, steps, BATCH))

    # Singletons appear with distinct transformations of the same source.
    def sample(k):
        times = counts[k]
        i = (times * a).astype("i8")
        other = (i + 1 + ((times - 1) * b).astype("i8")) % times
        first = ordered[starts[k] + i]
        second = ordered[starts[k] + other]
        if ((first == second) != (times == 1)).any() or not np.all(labels[first] == labels[second]):
            raise RuntimeError("wrong pair")
        return np.concatenate([first, second], axis=1)

    angles = np.tile(rng.integers(4, size=(steps, 1), dtype=np.int64), (1, 2 * BATCH))
    return sample(anchor), sample(mixed), angles


def targets(raw, cut):
    def center(z):
        return F.normalize(z.float() - z.float().mean(0), dim=-1)

    return torch.cat([center(raw[:cut]), center(raw[cut:])])


def agreement(h, t):
    """Angular agreement of off-diagonal within-domain entries of two kernels."""
    if h.shape[0] != t.shape[0] or h.shape[0] < 2:
        raise ValueError("Unpaired rows")

    def gram(x):
        z = F.normalize(x - x.mean(0), dim=-1)
        corr = z @ z.T
        return (corr - torch.diag_embed(corr.diagonal())).flatten()

    return 1 - F.cosine_similarity(gram(h), gram(t), dim=0)


def distill(h, t):
    p, q = h.chunk(2)
    a, b = t.chunk(2)
    return 0.25 * agreement(torch.cat((p[:32], q[:32])), torch.cat((a[:32], b[:32]))) + 0.75 * agreement(
        torch.cat((p[32:], q[32:])), torch.cat((a[32:], b[32:]))
    )


def metrics(z, episodes):
    right = z[episodes[:, 0:16:2]]
    v = z[episodes[:, 16]]
    scores = (v[:, None] * right).sum(-1)
    truth = episodes[:, 17]
    hits = scores.argmax(1) == truth
    return dict(
        right=int(hits.sum()),
        size=len(hits),
        rate=float(hits.float().mean()),
        log_p=float(-F.cross_entropy(scores * 28, truth)),
    )


def run_check(h, x, y, dev):
    first, second, angles = schedule(h, y)
    if len(np.unique(second)) < 0.999 * len(y):
        raise ValueError("Unused practice images")
    return (
        dict(
            order=[same(v) for v in (first, second, angles)],
            source=same(x),
            trainable=264864,
            observed_training_images=[len(np.unique(t)) for t in (first, second)],
            validation=same(dev),
        ),
        first,
        second,
        angles,
    )


def admission(inputs):
    if DRAWS.exists():
        raise FileExistsError(DRAWS)
    settings = assets(inputs)
    info, first, second, angles = run_check(*settings)
    pairs = first[:, :32]
    if not np.array_equal(pairs, second[:, :32]):
        raise RuntimeError("rehearsal mismatch")
    sig = read(Path("evidence/stream-v1/atlas/fit.json"))["manifest"]
    keep = load_reader(STROKE, "cpu")
    if (
        keep.views != 4
        or keep.model.output != 128
        or sum(z.numel() for z in keep.model.parameters()) != 264864
    ):
        raise ValueError("old state")
    write(
        DRAWS, dict(inputs=inputs, program=sha(__file__), atlas=sig, plan=info, updates=STEPS, seed=SEED)
    )
    print("closed", sha(DRAWS), info, flush=True)


def train_arm(name, initial, ink, y, order, turns, teacher, x_val, dev, nlabels):
    torch.manual_seed(SEED)
    rng = torch.Generator(device="cuda").manual_seed(SEED)
    network = deepcopy(initial).train().requires_grad_(True)
    ema = deepcopy(initial).eval().requires_grad_(False)
    bank = torch.nn.Parameter(torch.randn(nlabels, 128, device="cuda") * 0.01)
    params = [*network.parameters(), bank]
    opt = torch.optim.AdamW(params, lr=0.00072, betas=(0.9, 0.995), weight_decay=0.015, fused=True)

    def floating(net):
        return [v for v in net.state_dict().values() if v.is_floating_point()]

    old, new = floating(ema), floating(network)
    base = frames("cuda")
    measurements = []
    last = 0
    start = time.perf_counter()
    total = torch.zeros(7, device="cuda")
    for j in range(1, STEPS + 1):
        lr = (
            0.00072
            * min(1.0, j / 512)
            * (0.10 + 0.45 * (1 + math.cos(math.pi * max(j - 512, 0) / (STEPS - 512))))
        )
        opt.param_groups[0]["lr"] = lr
        ids = order[j - 1]
        tag = y[ids]
        src = augment(ink[ids], turns[j - 1], base, rng)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            z = network(src).float()
            with torch.no_grad():
                anchor = initial(src).float()
        pair, correct = loss(z, per=BATCH)
        retention = (1 - (z * anchor).sum(-1)).mean()
        classes = 22 * (z @ F.normalize(bank, dim=-1).T)
        classify = F.cross_entropy(classes, tag)
        similarity = distill(z, teacher[ids]) if name == "transfer" else retention * 0
        objective = 0.75 * pair + 0.25 * classify + 0.32 * retention + 0.65 * similarity
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 2.0, foreach=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(old, new, max(0.01, 2.0 / (j + 1)))
            total += torch.stack(
                (
                    objective.detach(),
                    pair.detach(),
                    classify.detach(),
                    retention.detach(),
                    similarity.detach(),
                    correct.detach(),
                    norm.detach(),
                )
            )
        if j in (1, 16, 64) or j % 512 == 0:
            average = total / (j - last)
            if not average.isfinite().all():
                raise ArithmeticError("Non-finite fit")
            rec = dict(
                step=j,
                lr=lr,
                seconds=time.perf_counter() - start,
                loss=average.tolist(),
                allocated=torch.cuda.max_memory_allocated(),
            )
            print(name, j, round(rec["seconds"], 2), [round(g, 4) for g in rec["loss"]], flush=True)
            measurements.append(rec)
            total.zero_()
            last = j
    seconds = time.perf_counter() - start
    file = STATES / (name + ".safetensors")
    save_file({k: v.contiguous().cpu() for k, v in ema.state_dict().items()}, str(file))
    restored = deepcopy(initial)
    restored.load_state_dict(load_file(str(file)), strict=True)
    z = features(ema, x_val, 4)
    verify = features(restored, x_val, 4)
    if not torch.equal(z, verify):
        raise ValueError("EMA validation drift")
    return dict(
        path=str(file),
        sha=sha(file),
        bytes=file.stat().st_size,
        updates=STEPS,
        n_weights=sum(v.numel() for v in network.parameters()),
        prototype=bank.numel(),
        seconds=seconds,
        trace=measurements,
        dev=metrics(z, dev),
    )


def fit(sched, teacher):
    start = time.perf_counter()
    if FIT.exists() or STATES.exists():
        raise FileExistsError(FIT)
    if not teacher or not sched or sha(DRAWS) != sched or sha(RESULT) != teacher:
        raise ValueError("signed teacher and schedule")
    d, r = read(DRAWS), read(RESULT)
    if r["inputs"] != d["inputs"] or d["program"] != sha(__file__) or sha(BANK) != r["sha256"]:
        raise ValueError("Input hash")
    h, x, y, t = assets(d["inputs"])
    check, a, b, angles = run_check(h, x, y, t)
    if check != d["plan"]:
        raise ValueError("Training plan changed")
    sets, v = enroll(SOURCE)
    vv = v[[i["index"] for i in sets["Validation"]]]
    with job(0.56) as runner:
        if runner.world != 1 or "4090" not in torch.cuda.get_device_name():
            raise ValueError("one 4090")
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        initial = (
            load_reader(STROKE, "cuda")
            .model.eval()
            .requires_grad_(False)
            .to(memory_format=torch.channels_last)
        )
        teacher_z = targets(load_file(str(BANK), device="cuda")["raw"], h["rehearsal_rows"])
        ink, labels, old, new, turns, dev, eps = [
            torch.from_numpy(i).cuda() for i in (x, y, a, b, angles, vv, t)
        ]
        original = metrics(features(initial, dev, 4), eps)
        STATES.mkdir()
        arms = {}
        for mode in ARMS:
            arms[mode] = train_arm(
                mode,
                initial,
                ink,
                labels,
                old if mode == "rehearsal" else new,
                turns,
                teacher_z,
                dev,
                eps,
                h["classes"],
            )
        chosen = max(ARMS, key=lambda k: arms[k]["dev"]["right"])
        stats = resources(start)
        if stats["swap"] or stats["allocated"] > 14 * 2**30 or stats["wall_seconds"] > 5400:
            raise RuntimeError(stats)
        if any(sha(m["path"]) != m["sha"] for m in arms.values()):
            raise ValueError("incomplete fit")
        write(
            FIT,
            dict(
                learning=sched,
                teacher=teacher,
                old=original,
                arms=arms,
                selected=chosen,
                cost=stats,
                order=[
                    "aggregate",
                    "margin",
                    "prototype",
                    "retention",
                    "distillation",
                    "margin_acc",
                    "norm",
                ],
            ),
        )
        print(
            "validated", sha(FIT), chosen, original, {k: v["dev"] for k, v in arms.items()}, flush=True
        )


if __name__ == "__main__":
    {"preflight": admission, "train": fit}[sys.argv[1]](*sys.argv[2:])
