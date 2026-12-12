"""Train a spelling-independent, CPU-sized detector. No scans or labels."""

from __future__ import annotations
import hashlib
import math
import random
import sys
import time
from pathlib import Path
import numpy as np
import cv2
from PIL import ImageFont
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from radial.stream_letterpress import STEP, NORMAL, CellVotes, votes
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import ASSETS, sha, read, write, EVIDENCE, ROOT

PUBLIC = EVIDENCE / "ancient"
LOCAL = ROOT / "ancient"
PLAN = "dea83449591974ef55cdc27607f90146fc122e8e81b90f57c80705ea9dc82744"
MODEL = LOCAL / "cells.safetensors"
FIT = PUBLIC / "fit.json"
FONTS = Path("/usr/share/fonts")
FACES = (
    ("truetype/arphic/ukai.ttc", 2),
    ("truetype/arphic/uming.ttc", 2),
    ("opentype/noto/NotoSerifCJK-Regular.ttc", 3),
    ("opentype/noto/NotoSerifCJK-Medium.ttc", 2),
    ("opentype/noto/NotoSerifCJK-Light.ttc", 3),
    ("opentype/noto/NotoSerifCJK-Bold.ttc", 0),
    ("opentype/noto/NotoSansCJK-Regular.ttc", 3),
)
SEED = 20270102
BATCH = 8
STEPS = 6144
LENGTH = 160


def bindings():
    if sha(PUBLIC / "cells.md") != PLAN:
        raise ValueError("Use the declared regime")
    return {
        str(k): sha(k)
        for k in (
            "radial/stream_inline.py",
            "radial/stream_letterpress.py",
            "research/train_stream_letterpress.py",
            ASSETS / "alphabet.json",
            *sorted({FONTS / p for p, _ in FACES}),
        )
    }


def masks(count):
    readings = [c for c in read(ASSETS / "alphabet.json")["alphabet"] if "\u4e00" <= c <= "\u9fff"]
    rng = random.Random(SEED)
    # The first part supplies frequent radicals and ideographs. Balance with
    # low-frequency complex characters selected from the entire print palette.
    symbols = list(dict.fromkeys(readings[: count // 2] + rng.sample(readings, count)))
    out = []
    for file, i in FACES:
        font = ImageFont.truetype(FONTS / file, 56, index=i)
        atlas = []
        used = set()
        for letter in symbols:
            mask = font.getmask(letter, mode="L")
            if min(mask.size) < 1:
                continue
            tile = np.asarray(mask, dtype=np.uint8).reshape(*mask.size[::-1])
            x, y, w, h = cv2.boundingRect(tile)
            bits = tile[y : y + h, x : x + w].copy()
            if not bits.size or bits.tobytes() in used:
                continue
            used.add(bits.tobytes())
            atlas.append(bits)
            if len(atlas) == count:
                break
        if len(atlas) < count * 0.85:
            raise RuntimeError("Unexpected typeface coverage")
        out.append(atlas)
    return out


def paste(page, bitmap, x, y, w, h):
    a, b = max(0, x), max(0, y)
    c, d = min(page.shape[1], x + w), min(page.shape[0], y + h)
    if c > a and d > b:
        patch = cv2.resize(bitmap, (w, h), interpolation=cv2.INTER_AREA)
        v = page[b:d, a:c]
        np.maximum(v, patch[b - y : d - y, a - x : c - x], out=v)


def fragment(fonts, g, r):
    n = LENGTH
    face = r.choice(fonts)
    img = np.zeros((n, n), dtype=np.uint8)
    width = r.uniform(20, 69)
    pitch = width * r.uniform(0.90, 1.20)
    height = width * r.uniform(0.89, 1.22)
    upper = -r.random() * height
    if r.random() < 0.22:
        upper = r.random() * n * 0.9
    bottom = n
    if r.random() < 0.18:
        bottom = r.uniform(max(n * 0.15, upper), n)
    gutter = r.random() < 0.77
    pause = r.uniform(0.0, 0.12)
    x = -r.random() * pitch
    pencils = r.choice([0, 0, 0, 0, 0, 1, 2, -1, -1, -2])
    stamps = []
    if r.random() < 0.25:
        cv2.line(img, (0, round(upper - 4)), (n, round(upper - 4)), r.randint(80, 255), r.randint(1, 3))
    if r.random() < 0.24:
        cv2.line(img, (0, round(bottom)), (n, round(bottom)), r.randint(80, 255), r.randint(1, 4))
    if r.random() < 0.1:
        # A seam, stamp edge, or dark border is not a character.
        u = r.randrange(0, n)
        cv2.line(img, (u, 0), (u + r.randrange(-3, 4), n), r.randint(145, 255), r.randint(1, 5))
    while x < n:
        split = 2 if r.random() < 0.25 and width > 33 else 1
        if gutter:
            cv2.line(
                img,
                (round(x), round(upper)),
                (round(x), round(bottom)),
                r.randint(46, 215),
                r.choice([1, 1, 1, 1, 1, 2]),
            )
        if r.random() > 0.10:
            for part in range(split):
                y = upper + r.choice([0.0, 0.0, 0.0, 0.0, r.random() * height, r.random() * 3 * height])
                dx = pitch / split
                dy = height if split == 1 else height * r.uniform(0.53, 0.84)
                while y < bottom:
                    x0 = x + dx * (0.5 + part) + dx * r.uniform(-0.045, 0.045)
                    y0 = y + dy * (0.5 + r.uniform(-0.05, 0.05))
                    if r.random() > pause:
                        m = r.choice(face)
                        mh, mw = m.shape
                        bw = dx * r.uniform(0.69, 0.98)
                        bh = dy * r.uniform(0.73, 0.99)
                        w = round(bw * min(1.0, mw / 45))
                        h = round(bh * min(1.0, mh / 45))
                        w, h = max(w, 2), max(h, 2)
                        paste(img, m, round(x0 - w / 2), round(y0 - h / 2), w, h)
                        # Target a generous context around a thin character. The
                        # foreground bounding box by itself could be one stroke.
                        if 0 <= x0 < n and 0 <= y0 < n:
                            stamps.append(
                                (
                                    x0,
                                    y0,
                                    min(dx, max(0.91 * dx, 1.04 * w)),
                                    min(dy, max(0.92 * dy, 1.04 * h)),
                                )
                            )
                        if r.random() < 0.09:
                            cv2.circle(
                                img,
                                (round(x0 + dx * 0.46), round(y0 + dy * 0.2)),
                                r.randint(1, 3),
                                r.randrange(20, 176),
                                r.choice([-1, 1]),
                            )
                    y += dy * r.uniform(0.94, 1.06)
        x += pitch * r.uniform(0.97, 1.03)
    if pencils:
        op = cv2.dilate if pencils > 0 else cv2.erode
        shape = r.choice([(2, 2), (1, 2), (2, 1)])
        img = cv2.addWeighted(img, 0.55, op(img, np.ones(shape, np.uint8)), 0.45, 0)
    angles = cv2.getRotationMatrix2D((n * 0.5, n * 0.5), r.uniform(-2.7, 2.7), 1.0)
    angles[0, 1] += r.uniform(-0.025, 0.025)
    img = cv2.warpAffine(img, angles, (n, n))
    if r.random() < 0.78:
        img = cv2.GaussianBlur(img, (5, 5), r.uniform(0.15, 1.13))
    tile = img.astype("f") * r.uniform(0.55 / 255.0, 1.43 / 255.0)
    if r.random() < 0.30:
        tile += np.flip(tile, 1) * r.uniform(0.05, 0.23)
    tile += g.standard_normal(tile.shape, dtype=np.float32) * r.uniform(0.0, 0.074)
    tile = tile.clip(0.0, 1.0)
    stamps = np.asarray(stamps, dtype="f").reshape(-1, 4)
    stamps[:, :2] = stamps[:, :2] @ angles[:, :2].T + angles[:, 2]
    stamps = stamps[(stamps[:, :2] >= 0).all(axis=1) & (stamps[:, :2] < n).all(axis=1)]
    return tile, stamps


def labels(regions):
    s = LENGTH // STEP
    a = np.zeros((5, s, s), dtype=np.float32)
    if not len(regions):
        return a
    x, y, w, h = regions.T
    axis = np.arange(s, dtype="f") * STEP + STEP / 2
    u = ((x[:, None] - axis) / w[:, None]) ** 2
    v = ((y[:, None] - axis) / h[:, None]) ** 2
    dist = u[:, None, :] + v[:, :, None]
    who = dist.argmin(0)
    j, i = np.nonzero(dist.min(0) < 0.32**2)
    if len(i):
        idx = who[j, i]
        a[0, j, i] = np.exp(-dist[idx, j, i] * 10.0)
        a[1, j, i] = (x[idx] - axis[i]) / NORMAL
        a[2, j, i] = (y[idx] - axis[j]) / NORMAL
        a[3, j, i] = np.log(w[idx] / NORMAL)
        a[4, j, i] = np.log(h[idx] / NORMAL)
    return a


def objective(net, x, y):
    preds = net(x)
    logit = preds[:, 0]
    distance = y[:, 0]
    bright = distance > 0
    heat = F.binary_cross_entropy_with_logits(logit, distance, reduction="none")
    # Negative-lattice imbalance is greatest in the margins.
    cls = heat * torch.where(bright, 2.0, 0.38 + 2 * logit.detach().sigmoid().square())
    match = F.smooth_l1_loss(preds[:, 1:], y[:, 1:], beta=0.09, reduction="none").sum(1)
    box = (match * distance).sum() / distance.sum().clamp_min(1)
    return cls.mean() + 0.7 * box


def run(mode):
    g = time.perf_counter()
    cg = cpu()
    assert mode in ("fit", "preflight")
    if mode == "fit" and (MODEL.exists() or FIT.exists()):
        raise FileExistsError("Preserve fitted locator")
    bind = bindings()
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    rng = np.random.Generator(np.random.PCG64(SEED))
    r = random.Random(SEED)
    net = CellVotes().to(memory_format=torch.channels_last)
    count = sum(p.numel() for p in net.parameters())
    assert count <= 180000
    fonts = masks(1536 if mode == "fit" else 48)
    print("ready", count, [len(v) for v in fonts], round(time.perf_counter() - g, 3))
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.015)
    total = STEPS if mode == "fit" else 16
    examples = 0
    stream = hashlib.sha256()
    curve = []
    for j in range(total):
        rate = 0.00006 + 0.00244 * 0.5 * (1 + math.cos(math.pi * j / total))
        opt.param_groups[0]["lr"] = rate
        x = []
        y = []
        for _ in range(BATCH):
            ink, truth = fragment(fonts, rng, r)
            x.append(ink)
            y.append(labels(truth))
            examples += len(truth)
            stream.update(ink)
            stream.update(truth.tobytes())
        opt.zero_grad(set_to_none=True)
        loss = objective(
            net,
            torch.from_numpy(np.stack(x)[:, None]).contiguous(memory_format=torch.channels_last),
            torch.from_numpy(np.stack(y)),
        )
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        if (j + 1) % 256 == 0 or j + 1 == total:
            curve.append(
                dict(
                    step=j + 1,
                    seconds=time.perf_counter() - g,
                    cells=examples,
                    rate=rate,
                    loss=loss.item(),
                    norm=norm.item(),
                )
            )
            print(j + 1, examples, round(loss.item(), 5), round(time.perf_counter() - g, 3))
    net.eval()
    with torch.inference_mode():
        test = torch.from_numpy(np.stack(x)[:, None])
        out = net(test)
        probes = [len(votes(v, 0.45)) for v in out.numpy()]
    assert np.isfinite(out.numpy()).all() and bindings() == bind
    if mode != "fit":
        print("done", probes, receipt(cg, g))
        return
    save_file({k: p.contiguous() for k, p in net.state_dict().items()}, MODEL)
    load = CellVotes().eval()
    from safetensors.torch import load_file

    load.load_state_dict(load_file(MODEL))
    with torch.inference_mode():
        delta = (out - load.to(memory_format=torch.channels_last)(test)).abs().max().item()
    assert delta == 0.0
    write(
        FIT,
        dict(
            code=bind,
            files={MODEL.name: sha(MODEL)},
            train=dict(
                seed=SEED,
                batch=BATCH,
                steps=total,
                samples=total * BATCH,
                sites=examples,
                hash=stream.hexdigest(),
                length=LENGTH,
                fonts=[len(f) for f in fonts],
            ),
            record=curve,
            policy=PLAN,
            parameters=count,
            bytes=MODEL.stat().st_size,
            probes=probes,
            restored_error=delta,
            cost=receipt(cg, g),
        ),
    )
    print("trained", sha(FIT), sha(MODEL), receipt(cg, g))


if __name__ == "__main__":
    run(sys.argv[1])
