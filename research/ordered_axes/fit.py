"""Predict a stable grid label and an orientation that must switch on reflection."""

from collections import Counter
from hashlib import sha256
from functools import lru_cache
import sys
import torch
from torch import nn
from PIL import Image
import numpy as np

from equisymbol.visual_dialogue import ordered_axes as a, page_phase as phase
from research.page_rhythm import select, fit as ridge
from research.twin_print import pairs, study as first, draw
from research.visual_dialogue import common as c
from . import study as s


@lru_cache(18000)
def serif(ch, fixed):
    img = select.square(ch)
    if fixed:
        return img
    # Preserve the entire bounding box, including the pale edges.
    ink = img.point([255 - j for j in range(256)]).getbbox()
    right = 0 if not ink else ink[2]
    left = 0 if not ink else ink[0]
    nominal = int(np.ceil(select.face()[0].getlength(" " if ch.isspace() else ch)))
    wide = max(1, nominal, right - left)
    x = max(0, min(left, 16 - wide // 2))
    if right > x + wide:
        x = right - wide
    return img.crop((x, 0, x + wide, 32))


def short(passage, question, rng, use_serif):
    width = int(rng.integers(18, 39)) * 32
    segments = int(rng.integers(4, 10))
    margin = list(map(int, rng.integers(0, 18, size=4)))
    lines = [question]
    for i in range(segments):
        n = min(len(passage), int(rng.integers(3, 28)))
        pos = int(rng.integers(0, len(passage) - n + 1))
        prefix = "" if (i % 3 == 1) else chr(ord("A") + i) + ". "
        lines.append(prefix + passage[pos : pos + n])
    if use_serif:
        try:
            for ch in "".join(lines):
                serif(ch, False)
        except ValueError:
            use_serif = False
    x0, y0, r, b = margin
    for face in draw.LAYOUTS:
        marks = []
        y = y0 - 32
        for line in lines:
            x = x0
            y += 32
            for ch in line:
                g = (
                    serif(ch, face == "fixed_cells")
                    if use_serif
                    else draw.tile(ch, face)
                )
                if x + g.width > x0 + width:
                    y += 32
                    x = x0
                marks.append((g, (x, y)))
                x += g.width
        page = Image.new("L", (x0 + width + r, y + 32 + b), 255)
        for g, xy in marks:
            page.paste(g, xy)
        yield page.convert("RGB")


def sheets(info, maximum=None):
    rng = np.random.default_rng(s.SEED)
    for i, row in enumerate(
        c.consume(pairs.FITTING, info["files"][pairs.FITTING.name])
    ):
        if maximum is not None and i >= maximum:
            break
        passage = row["passage"]
        for j, item in enumerate(row["examples"]):
            question = item["question"]
            fixed = [draw.page(passage, question, style) for style in draw.LAYOUTS]
            compact = list(short(passage, question, rng, bool((i + j) % 2)))
            for k, plates in enumerate((fixed, compact)):
                scale = (0.80, 1.11, 0.92, 1.20)[(i * 2 + j + k) % 4]
                for grid, img in zip((1, -1), plates, strict=True):
                    yield i, j, k, grid, (img, ridge.degrade(img, scale))


def observed(info):
    batches, labels = [], []
    raw = sha256()
    for i, j, k, grid, photos in sheets(info):
        pair = []
        for img in photos:
            raw.update(bytes.fromhex(phase._sha(img)))
            pair.append(a.features(img)[0])
        batches.append(pair)
        labels.append((grid, 1))
        if len(labels) % 512 == 0:
            print("clean/degraded pairs", len(labels), flush=True)
    x = np.asarray(batches)
    assert x.shape == (5192, 2, 2, a.SIZE)
    return x, np.asarray(labels, dtype=np.float64), raw.hexdigest()


def observations(x):
    centre = x.mean((0, 1, 2))
    scale = np.maximum(x.std((0, 1, 2)), 1e-4)
    z = np.clip((x - centre) / scale, -6.0, 6.0)
    h = np.concatenate((z, z[:, :, ::-1]), axis=-1)
    return centre, scale, torch.from_numpy(h)


def network():
    modules = []
    for n, p in zip(a.SIZES, a.SIZES[1:]):
        modules.extend([nn.Linear(n, p, dtype=torch.float64), nn.Tanh()])
    return nn.Sequential(*modules)


def project(raw):
    return torch.stack(
        (
            (raw[..., 0, 0] + raw[..., 1, 0]) * 0.5,
            (raw[..., 0, 1] - raw[..., 1, 1]) * 0.5,
        ),
        -1,
    )


def loss(net, pairs, y):
    z = net[:4](pairs)
    embedding = (z[:, 0] - z[:, 1]).square().mean()
    predicted = project(net[4:](z))
    score = (predicted - y[:, None, :]).square().mean()
    return score, embedding


def file(f, net, centre, scale):
    np.savez(
        f,
        centre=centre,
        scale=scale,
        **{"v" + str(i): p.detach().numpy() for i, p in enumerate(net.parameters())},
    )


def fit(x, y):
    torch.manual_seed(s.SEED)
    torch.use_deterministic_algorithms(True)
    centre, scale, shown = observations(x)
    truth = torch.from_numpy(y)
    net = network()
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.003, weight_decay=0.001, foreach=False
    )
    logs = []
    for epoch in range(30):
        order = torch.randperm(len(x))
        for take in order.split(64):
            opt.zero_grad(set_to_none=True)
            score, penalty = loss(net, shown[take], truth[take])
            (score + 0.1 * penalty).backward()
            if any(
                p.grad is None or not torch.isfinite(p.grad).all()
                for p in net.parameters()
            ):
                raise ArithmeticError("Invalid optical gradient")
            opt.step()
        with torch.no_grad():
            score, penalty = loss(net, shown, truth)
        logs.append(
            dict(
                epoch=epoch + 1,
                loss=float(score),
                agreement_error=float(penalty),
                order=c.digest(order.numpy().astype("<i8").tobytes()),
            )
        )
    with torch.inference_mode():
        raw = net(shown)
        projected = project(raw)
        correct = (projected * truth[:, None, :] > 0).all(-1)
        counts = Counter()
        for j, key in enumerate(("clean", "shaded")):
            counts[key] = int(correct[:, j].sum())
        # Captured before serialisation for the independent NumPy replay.
        checks = projected[:16].tolist()
    digest = c.install(s.MODEL, lambda f: file(f, net, centre, scale))
    return dict(
        state=digest,
        bytes=s.MODEL.stat().st_size,
        parameters=sum(p.numel() for p in net.parameters()),
        epochs=logs,
        correct=counts,
        checks=checks,
        updates=len(logs) * ((len(x) + 63) // 64),
    )


def main(pin):
    start = s.begin("fit")
    info = first.read("pairs", pin)
    assert info["fitting"] == 649
    f = "research/formal/OrderedAxes.lean"
    p = c.read(
        s.A / "proof.json",
        "99d884b4cecc27bd522a7b4dee731000b703d7261731a1a35049cf272e54fa4e",
    )
    assert p["modules"][f]["count"] == 11
    c.check(f, p["modules"][f]["source"])
    c.check(
        s.A / "theory.md",
        "783af64559287015e7b25258b1ad05b49e30a6952dc340fa736dec0b960347b6",
    )
    bound = s.bind(
        first.path("pairs"),
        s.PRIOR / "fit.py",
        s.PRIOR / "select.py",
        s.R / "fit.py",
        first.R / "pairs.py",
        first.R / "study.py",
        first.R / "draw.py",
        draw.FONT,
        select.FONT,
        c.M / "ordered_axes.py",
        c.M / "page_rhythm.py",
        c.M / "page_phase.py",
        f,
        s.A / "proof.json",
        s.A / "theory.md",
    )
    if s.MODEL.exists():
        raise FileExistsError(s.MODEL)
    x, y, h = observed(info)
    before = c.cost(start)
    spec = fit(x, y)
    s.publish(
        "fit",
        start,
        bound,
        pairs=pin,
        projections=h,
        preparation=before,
        examples=len(x),
        images=2 * len(x),
        features=c.digest(x.astype("<f8").tobytes()),
        **spec,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
