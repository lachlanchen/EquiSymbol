"""A single supervised course on the teaching pages, with three independent losses."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
from math import cos, pi
from time import perf_counter
import sys
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save, load

from equisymbol.document_eye import field_sight as eye, library
from research.named_drawings.study import money
from research.train_stream_corpus import energy
from . import study as f, teach, prompts as p
from .study import c

SCHEDULE = {"locate": (4800, 0.002), "word": (6000, 0.001), "date": (1000, 0.002)}
WEIGHTS = "reader.safetensors"
PHASE = ("book", "long", "short", "book", "long", "plain")


def stable(weights):
    output = sha256()
    for k in sorted(weights):
        output.update(k.encode() + b"\0")
        output.update(weights[k].detach().cpu().contiguous().numpy().tobytes())
    return output.hexdigest()


def letters(step):
    if not 1 <= step <= SCHEDULE["word"][0]:
        raise ValueError("Invalid step")
    if step <= 1800:
        return ("book", "plain")[(step - 1) % 2]
    return PHASE[(step - 1801) % len(PHASE)]


def rate(tag, step):
    n, maximum = SCHEDULE[tag]
    if not 1 <= step <= n:
        raise ValueError("Step outside course")
    warm = n // 20
    if step <= warm:
        return maximum * step / warm
    return maximum * (0.05 + 0.475 * (1 + cos(pi * (step - warm) / (n - warm))))


def read(pin):
    meta = f.get("preparation", pin)
    assert meta["seed"] == f.SEED
    for s in p.FONTS:
        c.check(s, meta["fonts"][s.name])
    assert meta["bindings"][str(f.A / "method.md")] == p.METHOD
    data = f.get("sources", meta["sources"])
    assert meta["teaching"] == data["files"][f.TRAIN] and data["qualified"]
    rows = f.rows(data, f.TRAIN)
    assert len(rows) == 4510
    return meta, data, rows


def initialize():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(f.SEED)
    net = eye.Reader().train()
    init = stable(net.state_dict())
    return net.cuda(), init


def forming(data, rows, bounded=False):
    group = defaultdict(list)
    for row in rows:
        group[row["key"], row["page"]].append(row)
    arrays = []
    by_page = {}
    for name in f.NAMES:
        book = f.pdf(name)
        c.check(book, data["books"][name]["pdf"])
        ids = sorted(n for k, n in group if k == name)
        if bounded:
            ids = ids[:7]
        with library.pdf(library.source(book)) as doc:
            for page in ids:
                items = group[name, page]
                sheet = teach.Sheet.make(library.render(doc, page - 1), items)
                by_page[name, page] = c.digest(sheet.gray.tobytes())
                for i, r in enumerate(items):
                    arrays.append((sheet, i, r["word"], r["code"]))
    assert any(q for *_, q in arrays)
    if not bounded:
        assert len(arrays) == len(rows) and len(by_page) == 681
    return arrays, c.digest("".join(by_page.values()))


def transfer(images, targets):
    return torch.as_tensor(images, device="cuda", dtype=torch.uint8), torch.as_tensor(
        targets, device="cuda", dtype=torch.int64
    )


def strip_data(meta, examples, bounded=False):
    g = np.random.default_rng(f.SEED + 1)
    book, code, words, tags = [], [], [], []
    for leaf, i, w, d in examples:
        for j in range(5):
            book.append(leaf.read(i, rng=g if j else None))
            words.append(teach.labels(w))
        if d:
            for j in range(13):
                code.append(leaf.read(i, tag=True, rng=g if j else None))
                tags.append([eye.CODES.index(n) for n in d])
    all_rows = {
        "book": transfer(np.stack(book), np.asarray(words)),
        "date": transfer(np.stack(code), np.asarray(tags)),
    }
    with np.load(f.private(meta, p.MATRIX), allow_pickle=False) as cfg:
        for k, n in meta["count"].items():
            x = cfg[k]
            y = cfg[k + "_letters"]
            assert x.shape == (n, 32, eye.LONG if k in ("broad", "long") else eye.STRIP)
            assert y.shape == (n, 16) and x.dtype == y.dtype == np.uint8
            assert np.min(y) >= 0 and np.max(y) <= 26 and np.min((y != 0).sum(1)) >= 1
            chunk = min(512, len(x)) if bounded else n
            all_rows[k] = transfer(x[:chunk], y[:chunk])
    if "broad" in all_rows:
        wide = all_rows.pop("broad")
        all_rows["long"] = tuple(
            torch.cat([a, b]) for a, b in zip(all_rows["long"], wide, strict=True)
        )
    return all_rows


def distort(x):
    # A horizontal shear is measured in pixels, independent of the strip length.
    n, h, w = x.shape
    image = x.float()[:, None]
    vals = torch.rand((n, 8), device=x.device) * 2 - 1
    a, b, s, d, dx, dy, e, f = vals.unbind(1)
    affine = torch.stack(
        [
            1 + 0.055 * a,
            0.095 * b * h / w,
            6 * dx / w,
            1.6 * s / h,
            1 + 0.09 * d,
            4 * dy / h,
        ],
        dim=1,
    ).view(n, 2, 3)
    grid = F.affine_grid(affine, image.shape, align_corners=False)
    out = F.grid_sample(image, grid, align_corners=False)
    out = (out[:, 0] * (1 + 0.22 * e[:, None, None])).clamp_(0, 255)
    return torch.where((f < -0.51)[:, None, None], image[:, 0], out)


def train_loss(module, name, step, banks, examples, rng, trace):
    if name == "locate":
        ids = rng.integers(0, len(examples), 24)
        sampled = [examples[k] for k in ids]
        a, b = zip(*(s.ink(i, rng) for s, i, *_ in sampled))
        x = torch.as_tensor(np.stack(a), device="cuda")
        t = torch.as_tensor(np.stack(b), device="cuda")
        batch = "locate"
    else:
        batch = letters(step) if name == "word" else "date"
        pictures, labels = banks[batch]
        size = 48 if batch == "long" else 96
        ids = rng.integers(len(pictures), size=size)
        index = torch.as_tensor(ids, device="cuda")
        x, t = distort(pictures[index]), labels[index]
    trace.update(batch.encode() + b"\0" + ids.tobytes())
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = module(x)
    if name == "locate":
        loss = teach.loss(logits, t)
    elif name == "word":
        loss = teach.read_loss(logits, t)
    else:
        loss = F.cross_entropy(logits.flatten(0, 1), t.flatten())
    return loss, batch, len(t)


def fit(module, name, banks, examples, short=False):
    probe = energy([0])
    began = perf_counter()
    opt = torch.optim.AdamW(
        module.parameters(), lr=rate(name, 1), weight_decay=0.01, fused=True
    )
    rng = np.random.default_rng(f.SEED + 2 + list(SCHEDULE).index(name))
    trace = sha256()
    events = []
    scores = []
    counts = Counter()
    start = began
    steps = range(1, SCHEDULE[name][0] + 1)
    if short:
        steps = [1, 2, 1802, 1803] if name == "word" else [1, 2]
    for step in steps:
        opt.param_groups[0]["lr"] = rate(name, step)
        opt.zero_grad(set_to_none=True)
        score, batch, n = train_loss(module, name, step, banks, examples, rng, trace)
        counts[batch] += n
        score.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            module.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        scores.append(torch.stack((score.detach(), norm.detach())))
        if step % 200 == 0 or step == steps[-1]:
            a = torch.stack(scores).cpu()
            assert torch.isfinite(a).all()
            events.append(
                dict(
                    step=step,
                    rate=rate(name, step),
                    mean=a[:, 0].mean().item(),
                    maximum_norm=a[:, 1].max().item(),
                    count=len(a),
                    seconds=perf_counter() - start,
                )
            )
            scores = []
            print(
                name,
                step,
                round(events[-1]["mean"], 6),
                round(events[-1]["seconds"], 2),
                flush=True,
            )
            start = perf_counter()
    torch.cuda.synchronize()
    post = energy([0])
    return dict(
        steps=len(steps),
        records=events,
        order=trace.hexdigest(),
        exposures=dict(counts),
        parameters=sum(x.numel() for x in module.parameters()),
        elapsed=perf_counter() - began,
        joules=money(probe, post),
        counter=[probe, post],
    )


def canonical(net):
    return {k: v.contiguous().detach().cpu() for k, v in net.state_dict().items()}


def check_weights(net):
    state = canonical(net)
    assert all(torch.isfinite(v).all() for v in state.values())
    blob = save(state)
    other = eye.Reader()
    other.load_state_dict(load(blob), strict=True)
    assert stable(other.state_dict()) == stable(state)
    return blob, stable(state)


def begin(stage, *paths):
    return f.begin(
        stage,
        f.R / "train.py",
        f.R / "teach.py",
        f.R / "prompts.py",
        f.S / "field_sight.py",
        f.S / "library.py",
        f.path("preparation"),
        f.path("sources"),
        f.A / "method.md",
        "equisymbol/visual_dialogue/word_vision.py",
        "research/named_drawings/study.py",
        "research/train_stream_corpus.py",
        *paths,
        gpu=True,
    )


def main(pin):
    tick, bind = begin("fit", f.path("preflight"), f.R / "preflight.py")
    before = energy([0])
    test = f.get("preflight", pin)
    meta, data, rows = read(test["preparation"])
    net, initial = initialize()
    assert initial == test["initial"] and test["restored"]
    start = perf_counter()
    examples, sheets = forming(data, rows)
    banks = strip_data(meta, examples)
    assert len(banks["book"][0]) == 4510 * 5 and len(banks["date"][0]) == 1562 * 13
    prepare_s = perf_counter() - start
    print("teaching", len(examples), prepare_s, flush=True)
    training = {}
    for branch in SCHEDULE:
        training[branch] = fit(getattr(net, branch), branch, banks, examples)
    assert sum(row["steps"] for row in training.values()) == 11800
    blob, digest = check_weights(net)
    assert digest != initial
    result = c.install(f.M / WEIGHTS, lambda fd: fd.write(blob))
    assert c.sha(f.M / WEIGHTS) == result
    after = energy([0])
    f.publish(
        "fit",
        tick,
        bind,
        preflight=pin,
        preparation=test["preparation"],
        sources=meta["sources"],
        seed=f.SEED,
        initial=initial,
        weights=digest,
        path=str(f.M / WEIGHTS),
        state=result,
        bytes=len(blob),
        parameters=sum(p.numel() for p in net.parameters()),
        updates=sum(v["steps"] for v in training.values()),
        samples=[before, after],
        joules=money(before, after),
        device=torch.cuda.get_device_name(),
        sectors=training,
        prepare_s=prepare_s,
        teaching_rasters=sheets,
        reserved=torch.cuda.max_memory_reserved(),
        allocated=torch.cuda.max_memory_allocated(),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
