"""Learn shared rectangular votes on the actual fit-only picture and print sources."""

import os
import time
import sys
import math
import hashlib
import random
import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from PyQt5.QtWidgets import QApplication
from safetensors.torch import save_file
from radial.stream_regions import Votes, Regions
from radial.stream_inline import Paragraph
from research.train_stream_contrast import (
    Corpus,
    RESULT,
    ROOT,
    admit,
    receipt,
    signatures as previous,
    H,
    W,
)
from research.stream_legend import sha, read, write

PUBLIC = RESULT / "regions"
LOCAL = ROOT / "regions"
TRIAL = PUBLIC / "preflight.json"
FIT = PUBLIC / "fit.json"
NET = LOCAL / "votes.safetensors"
ART = LOCAL / "training-images.json"
PLAN = "e3b7bbeccae630ec2bff435194421ba029a6694c9e731a2c03a40bfacf075f5d"
OLD = "66113a9ad90715a21cafc2e4f5a79c72873c2784d5e51ec354f3b9e6e7615e7a"
SEED = 551129
BATCH = 12
STEPS = 12288


def bindings():
    if sha(PUBLIC / "plan.md") != PLAN or sha(RESULT / "fit.json") != OLD:
        raise ValueError("wrong registration")
    files = [
        "research/train_stream_regions.py",
        "research/train_stream_contrast.py",
        "tests/test_stream_regions.py",
        "radial/stream_regions.py",
    ]
    return previous() | {k: sha(k) for k in files}


def irregular(r):
    """Geometric motifs in multiple orientations and proportions."""
    w, h = r.choice([(13, 64), (28, 64), (64, 14), (64, 26), (64, 64), (64, 64), (84, 48)])
    out = np.full((h, w), 255, "u1")
    thick = r.randint(1, 6)
    mode = r.choice([cv2.LINE_AA, cv2.LINE_8])
    darkness = r.randint(0, 45)
    if r.random() < 0.42:
        for _ in range(r.randint(1, 4)):
            x = r.randint(2, w - 3)
            y = r.randint(2, h - 3)
            if w > h:
                a, b = (0, y), (w - 1, min(h - 1, max(0, y + r.randint(-5, 5))))
            else:
                a, b = (x, 0), (min(w - 1, max(0, x + r.randint(-5, 5))), h - 1)
            cv2.line(out, a, b, darkness, thick, mode)
    else:
        for _ in range(r.randint(1, 3)):
            points = np.asarray([(r.randrange(w), r.randrange(h)) for j in range(r.randint(2, 8))], "i4")
            cv2.polylines(out, [points], r.random() < 0.4, darkness, thick, mode)
    return out


def source(smoke):
    corpus = Corpus("smoke" if smoke else "fit", smoke)
    r = corpus.r = corpus.source.r = random.Random(SEED + int(smoke))
    prior = corpus.source.inline

    def shape(face, ch):
        if r.random() < 0.14:
            corpus.tally["constructed"] += 1
            return irregular(r)
        a = prior(face, ch)
        if r.random() < 0.12:
            corpus.tally["compressed"] += 1
            h, w = a.shape
            if r.random() < 0.5:
                h = max(5, h // 2)
            else:
                w = max(5, w // 2)
            a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
        return a

    corpus.source.inline = shape
    return corpus


def batch(corpus, order):
    images = np.empty((BATCH, 1, H, W), "u1")
    labels = np.zeros((BATCH, 4), np.float32)
    r = corpus.r
    for i in range(BATCH):
        image, rect = corpus.draw()
        if rect is not None:
            labels[i] = rect
        # Avoid a telltale complete margin above or below an inline picture.
        # Leave the whole inserted shape untouched.
        q = r.random()
        if q < 0.15:
            u = round(labels[i, 1]) if rect else H // 3
            v = round(labels[i, 3]) if rect else H * 2 // 3
            image[: max(0, u - r.randrange(15))] = 255
            image[min(H, v + r.randrange(15)) :] = 255
            corpus.tally["short"] += 1
        elif q < 0.18:
            image = 255 - image
            image = np.clip(255 - image * 0.74, 0, 255).astype("u1")
        images[i, 0] = image
    order.update(images.tobytes())
    order.update(labels.tobytes())
    return 1 - torch.from_numpy(images).float() / 255, torch.from_numpy(labels)


def objective(outputs, labels):
    score, quality, range_map = outputs
    h, w = score.shape[1:]
    y, x = torch.meshgrid(
        torch.arange(h, dtype=score.dtype) * 4 + 2,
        torch.arange(w, dtype=score.dtype) * 4 + 2,
        indexing="ij",
    )
    a, b, r, s = labels[:, :, None, None].unbind(1)
    inside = (x >= a) & (x < r) & (y >= b) & (y < s)
    # Preserve a nearest voting location even for a 1-pixel-wide target.
    extra = (
        ((x - ((a + r) / 8).floor() * 4 - 2) == 0)
        & ((y - ((b + s) / 8).floor() * 4 - 2) == 0)
        & (s > b)
        & (r > a)
    )
    mask = inside | extra
    target = torch.stack([x - a, y - b, r - x, s - y], 3).clamp_min(0.15)[mask]
    pred = range_map.permute(0, 2, 3, 1)[mask]
    count = mask.sum((1, 2), keepdim=True).float().clamp(min=1)
    m = max(int((s > b).sum()), 1)
    scale = count.expand_as(score)[mask]
    positive = (F.softplus(-score[mask]) * torch.sigmoid(-score[mask]).pow(1.5) / scale).sum() / m
    # A fragment with thousands of easy negatives carries little weight.
    loss = F.softplus(score) * score.sigmoid().square() * (~mask)
    negative = loss.sum() / len(labels) / 12

    def width(z):
        return (z[:, :2] + z[:, 2:]).prod(-1)

    common = width(torch.minimum(pred, target))
    overlap = common / (width(pred) + width(target) - common).clamp_min(1.0e-4)
    quality_cost = F.binary_cross_entropy_with_logits(quality[mask], overlap.detach(), reduction="none")
    geometry = -overlap.clamp_min(0.001).log() + 0.4 * (pred - target).abs().mean(-1) / 16
    location = (geometry / scale).sum() / m
    calibration = (quality_cost / scale).sum() / m
    return positive + negative + 0.70 * location + 0.1 * calibration, torch.stack(
        [positive, negative, location, calibration]
    ).detach()


def starting_point():
    fitted = read(RESULT / "fit.json")
    old = Paragraph.load(ROOT / "inline.safetensors", expected=fitted["file"]["weights"], threshold=0.5)
    net = Votes()
    net.local.load_state_dict(old.net.local.state_dict())
    return net


def train(net, g, steps, start):
    net.train()
    old = list(net.local.parameters())
    new = list(net.texture.parameters()) + list(net.delta.parameters()) + list(net.predict.parameters())
    params = [{"params": old}, {"params": new}]
    opt = torch.optim.AdamW(params, weight_decay=0.01, lr=0.001)
    order = hashlib.sha256()
    curve = []
    stats = torch.zeros(4)
    avg = 0
    for i in range(1, steps + 1):
        lr = min(1, i / 180) * (0.53 + 0.47 * math.cos(i * math.pi / steps))
        opt.param_groups[0]["lr"] = lr * 0.00062
        opt.param_groups[1]["lr"] = lr * 0.0016
        inp, y = batch(g, order)
        opt.zero_grad(set_to_none=True)
        loss, parts = objective(net(inp), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        avg += 1
        stats += parts
        if i % 256 == 0 or i == steps:
            row = dict(step=i, seconds=time.perf_counter() - start, avg=(stats / avg).tolist())
            print("train", row, flush=True)
            curve.append(row)
            avg = 0
            stats.zero_()
    return curve, order.hexdigest(), np.rint((1 - inp[0, 0].numpy()) * 255).astype("u1")


def main(mode):
    if mode not in ("smoke", "fit"):
        raise ValueError("use smoke or fit")
    smoke = mode == "smoke"
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication([])
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    start = time.perf_counter()
    cg = admit()
    pins = bindings()
    out = TRIAL if smoke else FIT
    if NET.exists() or out.exists():
        raise FileExistsError(out)
    if not smoke and read(TRIAL)["inputs"] != pins:
        raise ValueError("input changed")
    g = source(smoke)
    net = starting_point()
    total = sum(p.numel() for p in net.parameters())
    first = net.predict.weight.detach().clone()
    if total > 130000 or not app:
        raise ValueError("too large")
    steps = 24 if smoke else STEPS
    curve, order, raw = train(net, g, steps, start)
    if not (net.predict.weight != first).any():
        raise ValueError("weights unchanged")
    sample = Image.fromarray(raw)
    out1 = Regions(net, 0.50).propose(sample)
    files = {}
    if not smoke:
        LOCAL.mkdir(exist_ok=True, parents=True)
        save_file(net.state_dict(), NET)
        write(ART, sorted(g.seen))
        files = dict(weights=sha(NET), art=sha(ART), size=NET.stat().st_size, preflight=sha(TRIAL))
        check = Regions.load(NET, expected=files["weights"], threshold=0.5)
        if check.propose(sample) != out1:
            raise ValueError("reload mismatch")
    if pins != bindings():
        raise ValueError("inputs changed")
    write(
        out,
        dict(
            inputs=pins,
            mode=mode,
            files=files,
            old=OLD,
            plan=PLAN,
            seed=SEED,
            parameters=total,
            batches=steps,
            examples=steps * BATCH,
            order=order,
            curve=curve,
            types=dict(g.tally),
            origins=dict(g.source.usage),
            cost=receipt(cg, start),
        ),
    )
    print("closed", sha(out), total, read(out)["cost"])


if __name__ == "__main__":
    main(sys.argv[1])
