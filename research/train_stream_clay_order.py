"""Fit a single class eye to the 31 designated tablets. No held-test annotations."""

from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import math
import time
import os
import sys
import numpy as np
import cv2
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from radial.stream_clay_context import (
    Eye,
    images,
    evaluate,
    probabilities,
    normal,
    incoming,
    kernel,
    chains,
    representatives,
    restore,
    K,
)
from radial.stream_locator import Spot, line_order
from radial.stream_folio import Folio, Glyph
from research.stream_runtime import job
from research.stream_tablets import training
from research.stream_clay_order import LOCAL, STUDY, PIN, ready, write, sha, SOURCES, verified, CARD
from research.emit_stream_inline import cpu, receipt

SEED = 20261226
BATCH = 96
STEPS = 3072
TEMPS = (0.75, 1.0, 1.25, 1.5, 2.0, 3.0)
POWERS = (0.25, 0.5, 0.75, 1.0)
ADMIT = STUDY / "eye-check.json"
FIT = STUDY / "fit.json"
BANK = LOCAL / "gallery"
X = LOCAL / "eyes.npz"


def code():
    return {
        p: sha(p)
        for p in (
            "research/train_stream_clay_order.py",
            "radial/stream_clay_context.py",
            "radial/stream_folio.py",
            "radial/stream_factor_code.py",
            "radial/stream_locator.py",
            "research/stream_runtime.py",
        )
    }


def arrange(name, image, records):
    marks = []
    ids = defaultdict(list)
    for row in records["boxes"]:
        s = Spot(tuple(row["box"]), 1.0)
        marks.append(s)
        ids[s.box].append(row)
    sequence = line_order(marks)
    cells = []
    labels = []
    keys = []
    for item in sequence:
        record = ids[item.box].pop(0)
        cells.append(Glyph.from_image(image.crop(item.box), box=item.box, line=item.line))
        labels.append(record["label"] - 1)
        keys.append((name, record["index"]))
    return Folio(tuple(cells)), np.asarray(labels, np.int64), keys


def collect(part):
    cells = []
    targets = []
    starts = []
    lengths = []
    addresses = []
    for name, image, rows in training(part, PIN):
        piece, z, ids = arrange(name, image, rows)
        cells.extend(piece.cells)
        targets.extend(z)
        addresses.extend(ids)
        lengths.append(len(piece))
        starts.extend(chains(piece.cells))
    starts = np.asarray(starts, bool)
    labels = np.asarray(targets, np.int64)
    assert all(0 <= v < K for v in labels) and len(set(addresses)) == len(addresses)
    return cells, labels, starts, lengths


def schedule():
    return np.random.Generator(np.random.PCG64(SEED)).integers(
        0, 3080, size=(STEPS, BATCH), dtype=np.int64
    )


def summary(samples):
    cells, y, bounds, lengths = samples
    pixels, aspects = images(cells)
    h = sha256()
    for x in (pixels, aspects, y, bounds):
        h.update(x.tobytes())
    for g in cells:
        h.update(bytes.fromhex(g.digest))
    return (
        pixels,
        aspects,
        dict(
            count=len(cells),
            classes=len(set(y)),
            tablets=len(lengths),
            lines=int(bounds.sum()),
            material=h.hexdigest(),
        ),
    )


def perturb(x, a, generator):
    b = len(x)
    draw = torch.rand((b, 14), device=x.device, generator=generator) * 2 - 1
    theta = draw[:, 0] * 0.11
    cx, sx = theta.cos(), theta.sin()
    ax = 1 + draw[:, 1] * 0.18
    ay = 1 + draw[:, 2] * 0.18
    affine = torch.stack(
        [ax * cx, -ay * sx + 0.09 * draw[:, 3], 0.14 * draw[:, 4], ax * sx, ay * cx, 0.14 * draw[:, 5]],
        dim=1,
    ).view(b, 2, 3)
    u = F.affine_grid(affine, x.shape, align_corners=False)
    z = F.grid_sample(x.float(), u, padding_mode="reflection", align_corners=False)
    f = draw[..., None, None]
    center = z.mean((-1, -2), keepdim=True)
    shade = (f[:, 6:7] * u[:, :, :, 0][:, None] + f[:, 7:8] * u[:, :, :, 1][:, None]) * 16
    high = z - F.avg_pool2d(z, 3, 1, 1, count_include_pad=False)
    noise = torch.randn(z.shape, device=x.device, generator=generator)
    z = (
        (z - center) * (1 + 0.36 * f[:, 8:9])
        + center
        + shade
        + high * (0.6 * f[:, 9:10])
        + f[:, 10:11] * 23
        + noise * (3 * (f[:, 11:12] + 1))
    )
    return z.clamp_(0, 255), a + (ay / ax).log()


def assess(logits, y, active, starts, matrix):
    valid = active[y]
    a = np.flatnonzero(valid)
    if not len(a):
        raise ValueError("No in-vocabulary development targets")

    def loss(table):
        return float(-np.log(table[a, y[a]]).mean())

    raw = logits.astype(np.float64)
    z = np.logaddexp.reduce(raw, axis=1) - raw[np.arange(len(y)), y]
    eye = {t: loss(probabilities(logits, active, t)) for t in TEMPS}
    tau = min(eye, key=eye.get)
    v = probabilities(logits, active, tau)
    trans = kernel(matrix)
    laws = {power: normal(v * incoming(v, starts, trans**power)) for power in POWERS}
    values = {p: loss(q) for p, q in laws.items()}
    beta = min(values, key=values.get)
    return dict(
        nats=float(z.mean()),
        temperature=tau,
        eye=list(eye.values()),
        power=beta,
        scores=list(values.values()),
        unseen=int((~valid).sum()),
        detected=int((v.argmax(1) == y).sum()),
        contextual=int((laws[beta].argmax(1) == y).sum()),
        n=len(y),
    )


def package(net, logits, train, dev, mat, params, dest):
    cells, labels, _, _ = train
    _, features = evaluate(net, *images(cells))
    choices = representatives(labels, features)
    payload = {k: v.detach().contiguous().cpu() for k, v in net.state_dict().items()}
    for k, idx in choices.items():
        payload["image." + str(k)] = torch.from_numpy(cells[idx].pixels().copy())
    payload["pair"] = torch.tensor(mat, dtype=torch.int64)
    dest.mkdir(parents=True, exist_ok=False)
    body = dest / "bank.safetensors"
    save_file(payload, str(body))
    spec = dict(
        format="clay/v1",
        temperature=params["temperature"],
        power=params["power"],
        slots=sorted(choices),
        payload=sha(body),
    )
    write(dest / "bank.json", spec)
    pin = sha(dest / "bank.json")
    out = restore(dest, pin, device=next(net.parameters()).device)
    if any(out.gallery[k].digest != cells[idx].digest for k, idx in choices.items()):
        raise ValueError("replaced prototype")
    replay = evaluate(out.net, *images(dev[0]))[0]
    if not np.array_equal(replay, logits):
        raise ValueError("Changed outputs after restore")
    return dict(
        bank=pin,
        asset=sha(body),
        slots=len(choices),
        bytes=body.stat().st_size + (dest / "bank.json").stat().st_size,
    ), features


def rate(step):
    return (
        0.002
        * min(1, step / 128)
        * (0.025 + 0.975 * (1 + math.cos(math.pi * max(0, step - 128) / (STEPS - 128))) * 0.5)
    )


def fit(owner, pin):
    t = time.perf_counter()
    if FIT.exists() or BANK.exists() or X.exists():
        raise FileExistsError(BANK)
    admission = verified(ADMIT, pin)
    assert code() == admission["code"]
    mat = ready(admission["source"])
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    torch.backends.cudnn.allow_tf32 = False
    device = owner.device
    train, dev = collect("fit"), collect("dev")
    x, a, data = summary(train)
    dx, da, check = summary(dev)
    assert data == admission["train"] and check == admission["dev"]
    indices = schedule()
    assert sha256(indices.tobytes()).hexdigest() == admission["order"]
    order = torch.as_tensor(indices, device=device)
    pixels, aspects, y = map(lambda p: torch.as_tensor(p, device=device), (x, a, train[1]))
    supported = np.bincount(train[1], minlength=K) > 0
    generator = torch.Generator(device=device).manual_seed(SEED)
    net = Eye().to(device, memory_format=torch.channels_last)
    ema = deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.03, fused=True)
    logs = []
    losses = []
    retained = []
    start = time.perf_counter()
    for step, idx in enumerate(order, 1):
        u, aspect = perturb(pixels.index_select(0, idx), aspects.index_select(0, idx), generator)
        for g in opt.param_groups:
            g["lr"] = rate(step)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = net(u, aspect)
        loss = F.cross_entropy(logits.float(), y.index_select(0, idx), label_smoothing=0.04)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            momentum = max(0.035, 2 / (1 + step))
            torch._foreach_lerp_(
                list(ema.parameters()), [p.detach() for p in net.parameters()], momentum
            )
            for p, q in zip(ema.buffers(), net.buffers(), strict=True):
                if p.dtype.is_floating_point:
                    p.lerp_(q, momentum)
                else:
                    p.copy_(q)
        losses.append(torch.stack((loss.detach(), norm.detach())))
        if step % 512 == 0:
            avg = torch.stack(losses).mean(0).tolist()
            losses.clear()
            if not all(math.isfinite(n) for n in avg):
                raise FloatingPointError("nonfinite training state")
            logits, _ = evaluate(ema, dx, da)
            stats = assess(logits, dev[1], supported, dev[2], mat)
            logs.append(
                dict(
                    step=step,
                    loss=avg[0],
                    grad=avg[1],
                    validation=stats,
                    seconds=time.perf_counter() - start,
                )
            )
            retained.append((deepcopy(ema.state_dict()), logits))
            print(
                step,
                round(avg[0], 4),
                stats["nats"],
                stats["detected"],
                stats["contextual"],
                round(time.perf_counter() - start, 2),
            )
    best = min(rec["validation"]["nats"] for rec in logs)
    chosen = next(i for i, rec in enumerate(logs) if rec["validation"]["nats"] <= best + 0.01)
    state, saved = retained[chosen]
    ema.load_state_dict(state)
    deployment, features = package(ema, saved, train, dev, mat, logs[chosen]["validation"], BANK)
    with X.open("xb") as f:
        np.savez(f, features=features, labels=train[1], dev=saved)
    assert code() == admission["code"]
    write(
        FIT,
        dict(
            code=code(),
            input=pin,
            source=admission["source"],
            seed=SEED,
            parameters=sum(p.numel() for p in ema.parameters()),
            updates=STEPS,
            exposures=int(indices.size),
            coverage=int(len(np.unique(indices))),
            curves=logs,
            selected=chosen,
            settings=logs[chosen],
            model=deployment,
            features=sha(X),
            invocation=os.environ.get("INVOCATION_ID"),
            devices=owner.usage(),
            wall=time.perf_counter() - t,
        ),
    )
    print("terminal", sha(FIT), deployment)


def check(pin):
    t = time.perf_counter()
    cg = cpu()
    if ADMIT.exists():
        raise FileExistsError(ADMIT)
    mat = ready(pin)
    fixed = code()
    train, dev = collect("fit"), collect("dev")
    pixels, aspect, data = summary(train)
    dx, da, devdata = summary(dev)
    order = schedule()
    assert data["count"] == 3080 and devdata["count"] == 175 and np.unique(order).size == 3080
    torch.manual_seed(SEED)
    net = Eye().to(memory_format=torch.channels_last)
    num = sum(p.numel() for p in net.parameters())
    assert num < 1_500_000
    head = order[0, :16]
    batch = perturb(
        torch.from_numpy(pixels[head]),
        torch.from_numpy(aspect[head]),
        torch.Generator().manual_seed(SEED),
    )
    out, rep = net(*batch)
    loss = F.cross_entropy(out, torch.as_tensor(train[1][head]), label_smoothing=0.04)
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
    assert np.isfinite(evaluate(net.eval(), dx, da)[0]).all()
    assert sha(SOURCES) == PIN and verified(CARD, pin)["full"]["pairs"] == int(mat.sum())
    assert code() == fixed
    write(
        ADMIT,
        dict(
            code=fixed,
            source=pin,
            order=sha256(order.tobytes()).hexdigest(),
            train=data,
            dev=devdata,
            parameters=num,
            loss=float(loss.detach()),
            resources=receipt(cg, t),
        ),
    )
    print(sha(ADMIT), data, devdata, num)


if __name__ == "__main__":
    if sys.argv[1] == "test":
        check(sys.argv[2])
    elif sys.argv[1] == "fit":
        with job(fraction=0.49) as owner:
            fit(owner, sys.argv[2])
    else:
        raise ValueError("expected test or fit")
