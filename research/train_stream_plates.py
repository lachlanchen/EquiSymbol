"""Original historical drawing detection. Only FIT and DEV labels enter here."""

from __future__ import annotations

from collections import Counter
import math
import os
import resource
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from safetensors.torch import save
import torch
from torch.nn import functional as F

from radial.stream_plate import BASE, ROLES, STEP, Specimens, PageReader, select, plane
from research.review_stream_plates import INDEX, marked_sources
from research.stream_plate_sources import PRIVATE, PUBLIC, BOOKS, acquire, sha, write, RESERVATION

GOLD = "cfabb29f9ccb2acc69eee4f1b3e94209f5006203b857bf04a330d63550390f5f"
FIT = PUBLIC / "fit.json"
CONF = PRIVATE / "sensor"
SEED = 881170
STEPS = 4096
BATCH = 8
SIZE = 160
GRID = SIZE // STEP
FILES = (
    "research/train_stream_plates.py",
    "radial/stream_plate.py",
    "research/stream_plate_sources.py",
    "research/annotate_stream_plates.py",
    "research/review_stream_plates.py",
    "tests/test_stream_plates.py",
    "radial/stream_folio.py",
    PUBLIC / "training.md",
    RESERVATION,
    INDEX,
)


def bindings():
    if sha(INDEX) != GOLD:
        raise ValueError("Expected original closed marks")
    return {str(f): sha(f) for f in FILES}


def rows(part):
    if part not in ("fit", "dev"):
        raise ValueError("No test input")
    for row, labels in marked_sources(part, GOLD):
        scan = acquire(row)
        if part == "fit":
            x, (sx, sy) = plane(scan)
            boxes = np.asarray(
                [[*r["box"], ROLES.index(r["kind"])] for r in labels], np.float32
            ).reshape(-1, 5)
            boxes[:, :4] *= np.array([sx, sy, sx, sy], np.float32)
            yield x, boxes
        else:
            yield row, scan, labels


def patch(entry, rng):
    g, boxes = entry
    h, w = g.shape
    if len(boxes) and rng.random() < 0.75:
        x, y, u, v, _ = boxes[rng.integers(len(boxes))]
        focus = np.array([(x + u) * 0.5, (y + v) * 0.5]) + rng.uniform(-50, 50, 2)
    else:
        focus = rng.uniform([6, 6], [w - 6, h - 6])
    scale = rng.uniform(0.74, 1.26)
    ratio = rng.uniform(0.89, 1.12)
    angle = rng.uniform(-1.85, 1.85)
    m = cv2.getRotationMatrix2D(tuple(focus), angle, scale)
    m[0, :2] *= ratio
    m[:, 2] = SIZE / 2 - m[:, :2] @ focus
    data = cv2.warpAffine(g, m, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if rng.random() < 0.24:
        data = cv2.GaussianBlur(data, (3, 3), rng.uniform(0.2, 0.88))
    if rng.random() < 0.15:
        data += rng.standard_normal(data.shape, dtype=np.float32) * rng.uniform(0.002, 0.042)
    data *= rng.uniform(0.7, 1.45)
    data += rng.uniform(-0.04, 0.09)
    np.clip(data, 0.0, 1.0, out=data)
    centers = (boxes[:, :2] + boxes[:, 2:4]) * 0.5 @ m[:, :2].T + m[:, 2]
    lengths = (boxes[:, 2:4] - boxes[:, :2]) @ np.abs(m[:, :2].T)
    ok = ((centers >= 0) & (centers < SIZE)).all(1)
    return data, np.column_stack([centers, lengths, boxes[:, 4]])[ok]


def dense_targets(boxes):
    out = np.zeros((6, GRID, GRID), dtype="f4")
    for x, y, w, h, label in boxes:
        cx, cy = x / STEP - 0.5, y / STEP - 0.5
        a, b = max(0, round(cx) - 3), max(0, round(cy) - 3)
        u, v = min(GRID, round(cx) + 4), min(GRID, round(cy) + 4)
        dx, dy = cx - np.arange(a, u), cy - np.arange(b, v)
        amt = np.exp(-0.5 * (np.square(dx[None, :]) + np.square(dy[:, None])) / (0.85**2))
        target = out[:, b:v, a:u]
        values = np.ones_like(target)
        values[0] = amt
        values[1] = dx[None, :] * STEP / 8
        values[2] = dy[:, None] * STEP / 8
        values[3] = math.log(w / BASE)
        values[4] = math.log(h / BASE)
        values[5] = label
        np.copyto(target, values, where=amt >= target[0])
    return out


def batch(examples, rng):
    x = np.empty((BATCH, 1, SIZE, SIZE), dtype="f4")
    labels = np.empty((BATCH, 6, GRID, GRID), dtype="f4")
    for b in range(BATCH):
        x[b, 0], truth = patch(examples[rng.integers(len(examples))], rng)
        labels[b] = dense_targets(truth)
    return torch.from_numpy(x), torch.from_numpy(labels)


def losses(logits, labels):
    field = logits[:, 0]
    strength = labels[:, 0]
    total = strength.sum().clamp(min=1.0)
    p = field.sigmoid()
    detect = (
        strength * F.softplus(-field) + (1 - strength).pow(3) * F.softplus(field) * p.square()
    ).sum() / total
    region = F.smooth_l1_loss(logits[:, 1:5], labels[:, 1:5], beta=0.20, reduction="none").sum(1)
    role = F.cross_entropy(logits[:, 5:], labels[:, 5].long(), reduction="none")
    box = (region * strength).sum() / total
    kind = (role * strength).sum() / total
    return torch.stack([detect, box, kind])


def iou(A, B):
    a = np.asarray(A, np.float64).reshape(-1, 4)
    b = np.asarray(B, np.float64).reshape(-1, 4)
    xy = np.maximum(a[:, None, :2], b[:, :2])
    uv = np.minimum(a[:, None, 2:], b[:, 2:])
    inter = np.maximum(0, uv - xy).prod(-1)
    union = (a[:, 2:] - a[:, :2]).prod(-1)[:, None] + (b[:, 2:] - b[:, :2]).prod(-1) - inter
    return inter / union.clip(min=1.0)


def match(A, B):
    m = iou(A, B)
    # A strictly positive integer edge reward exceeds every possible sum of
    # secondary IoUs so a smaller matching can never be preferred.
    r, c = linear_sum_assignment(-(m >= 0.5).astype(float) * (max(m.shape) + 1 + m))
    return [(int(i), int(j), float(m[i, j])) for i, j in zip(r, c) if m[i, j] >= 0.5]


def region_sum(table, rect):
    x, y, u, v = rect
    if u <= x or v <= y:
        return 0
    return int(table[v, u] - table[y, u] - table[v, x] + table[y, x])


def page(ink, truth, boxes, roles=None):
    matches = match([s["box"] for s in truth], boxes)
    n = len(matches)
    ink_found = 0
    ink_total = sum(region_sum(ink, t["box"]) for t in truth)
    full_ink = 0
    same = 0
    for i, j, m in matches:
        x, y, u, v = truth[i]["box"]
        ax, ay, au, av = boxes[j]
        recovered = region_sum(ink, (max(x, ax), max(y, ay), min(u, au), min(v, av)))
        ink_found += recovered
        full_ink += int(recovered == region_sum(ink, truth[i]["box"]))
        same += int(roles is not None and roles[j] == truth[i]["kind"])
    return Counter(
        n=1,
        marks=len(truth),
        items=len(boxes),
        match=n,
        role=same,
        complete=int(n == len(truth) == len(boxes)),
        ink=ink_total,
        recovered=ink_found,
        all_ink=full_ink,
    )


def summary(c):
    s = {k: int(v) for k, v in sorted(c.items())}

    def frac(a, b):
        return c[a] / max(1, c[b])

    s.update(
        f1=2 * c["match"] / max(1, c["marks"] + c["items"]),
        precision=frac("match", "items"),
        recall=frac("match", "marks"),
        dark_recall=frac("recovered", "ink"),
        role_recall=frac("role", "marks"),
        perfect_rate=frac("complete", "n"),
    )
    return s


def aggregate(records):
    total = Counter()
    results = {b: Counter() for b in BOOKS}
    for book, counts in records:
        total.update(counts)
        results[book].update(counts)
    row = summary(total)
    row["books"] = {b: summary(c) for b, c in results.items()}
    row["equal_book_f1"] = sum(r["f1"] for r in row["books"].values()) / len(BOOKS)
    return row


def calibrate(net, dev, step):
    reader = PageReader(net, 0.15, 0.0)
    ready = []
    for meta, picture, truth in dev:
        raw = reader.proposals(picture)
        array = cv2.integral((np.asarray(picture) < 186).astype("u1"))
        ready.append((meta["book"], picture.size, truth, array, raw))
    for i in range(15, 96, 5):
        threshold = i / 100
        for pad in (0.0, 0.04, 0.08):
            records = []
            for name, size, truth, array, raw in ready:
                items = select(raw, size, threshold, pad)
                c = page(array, truth, [s.box for s in items], [s.role for s in items])
                records.append((name, c))
            result = aggregate(records)
            score = (
                0.45 * result["f1"]
                + 0.25 * result["equal_book_f1"]
                + 0.20 * result["dark_recall"]
                + 0.10 * result["perfect_rate"]
            )
            yield dict(score=score, step=step, threshold=threshold, pad=pad, result=result)


def choice(row):
    return (row["score"], row["threshold"], -row["pad"], -row["step"])


def lr(step):
    phase = max(0.0, step - 160) / (STEPS - 160)
    return min(step / 160, 1.0) * (0.00008 + 0.00192 * (1 + math.cos(phase * math.pi)) * 0.5)


def main():
    if FIT.exists() or CONF.exists():
        raise FileExistsError("Cannot replace existing page sensor")
    started = time.monotonic()
    inputs = bindings()
    torch.manual_seed(SEED)
    rng = np.random.Generator(np.random.PCG64(SEED))
    examples = list(rows("fit"))
    dev = list(rows("dev"))
    assert len(examples) == 134 and len(dev) == 32
    net = Specimens().to(memory_format=torch.channels_last)
    n = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=lr(1), weight_decay=0.02)
    CONF.mkdir(parents=True, exist_ok=False)
    print("fit", n, len(examples), sum(len(a) for _, a in examples), "dev", len(dev))
    checkpoints = {}
    losses_sum = torch.zeros(3)
    ledger = []
    scores = []
    for step in range(1, STEPS + 1):
        opt.param_groups[0]["lr"] = lr(step)
        net.train()
        x, labels = batch(examples, rng)
        pred = net(x)
        z = losses(pred, labels)
        loss = z[0] + 1.7 * z[1] + 0.55 * z[2]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        losses_sum += z.detach()
        if step % 128 == 0:
            record = dict(
                step=step, seconds=time.monotonic() - started, loss=(losses_sum / 128).tolist()
            )
            ledger.append(record)
            print(step, record)
            losses_sum.zero_()
        if step % 1024 == 0:
            raw = save({k: t.detach().cpu().contiguous() for k, t in net.state_dict().items()})
            path = CONF / ("step-%04d.safetensors" % step)
            path.write_bytes(raw)
            checkpoints[step] = sha(path)
            scores.extend(list(calibrate(net, dev, step)))
            top = max(scores, key=choice)
            print(
                "selection", top["step"], top["threshold"], top["pad"], top["score"], top["result"]["f1"]
            )
    best = max(scores, key=choice)
    selected = CONF / ("step-%04d.safetensors" % best["step"])
    weight = checkpoints[best["step"]]
    assert weight == sha(selected)
    os.link(selected, CONF / "reader.safetensors")
    card = CONF / "reader.json"
    write(card, dict(weight=weight, threshold=best["threshold"], pad=best["pad"], step=best["step"]))
    reloaded = PageReader.load(card, sha(card))
    replay = max(calibrate(reloaded.net, dev, best["step"]), key=choice)
    if replay != best:
        raise ValueError("Changed development results after restore")
    assert inputs == bindings()
    report = dict(
        bindings=inputs,
        weight=weight,
        card=sha(card),
        weights=checkpoints,
        seed=SEED,
        steps=STEPS,
        batch=BATCH,
        parameters=n,
        stored_bytes=selected.stat().st_size,
        torch=str(torch.__version__),
        opencv=cv2.__version__,
        seconds=time.monotonic() - started,
        cpu=time.process_time(),
        run=os.environ.get("INVOCATION_ID"),
        peak_kib=resource.getrusage(0).ru_maxrss,
        metrics=ledger,
        selected=best,
        curve=scores,
    )
    write(FIT, report)
    print("result", sha(FIT), best)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    main()
