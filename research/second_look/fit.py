"""Train a single predictor on the support of paired visual changes."""

from collections import Counter, defaultdict
from hashlib import sha256
import random
import sys
from time import monotonic
from safetensors.torch import save
import torch
import torch.nn.functional as F

from equisymbol.visual_dialogue import change_field as layer
from research.twin_print import pairs, draw
from research.visual_dialogue import common as c
from . import prints, study as s


def signals(spec):
    data = defaultdict(list)
    panels = Counter()
    log = sha256()
    changed = total = 0
    example = None
    for i, a in enumerate(c.consume(pairs.FITTING, spec["files"][pairs.FITTING.name])):
        q = [r["question"] for r in a["examples"]]
        assert len(q) == 2 and q[0] != q[1]
        for face in draw.LAYOUTS:
            for view, images in prints.training(a["passage"], q, face):
                mask = prints.change(images)
                log.update(mask.tobytes())
                changed += int(mask.sum())
                total += len(mask)
                y = torch.from_numpy(mask.reshape(-1, 8).mean(1).astype("f4"))
                if example is None:
                    example = images[0]
                for page in images:
                    u = layer.ink(page)
                    assert u.shape == (page.height // 4, 256)
                    log.update(u)
                    data[page.height].append((torch.from_numpy(u), y))
                    panels[face + "-" + view] += 1
        if (i + 1) % 192 == 0:
            print("paired pages", i + 1, flush=True)
    assert set(panels.values()) == {1298} and len(panels) == 6
    return (
        data,
        dict(rows=total, changed=changed, panels=panels, projection=log.hexdigest()),
        example,
    )


def batches(data, rng):
    blocks = []
    for height, group in sorted(data.items()):
        seq = list(range(len(group)))
        rng.shuffle(seq)
        for j in range(0, len(seq), 16):
            blocks.append((height, seq[j : j + 16]))
    rng.shuffle(blocks)
    for height, indices in blocks:
        a, b = zip(*(data[height][i] for i in indices), strict=True)
        yield height, indices, torch.stack(a), torch.stack(b)


def fit(table):
    rng = random.Random(s.SEED)
    torch.manual_seed(s.SEED)
    model = layer.Model()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    progress = []
    for i in range(5):
        n = 0
        steps = 0
        loss = error = 0.0
        trace = sha256()
        t = monotonic()
        for h, ids, image, target in batches(table, rng):
            trace.update(c.orjson.dumps([h, ids]))
            opt.zero_grad(set_to_none=True)
            logits = model(image)
            assert logits.shape == target.shape
            value = F.binary_cross_entropy_with_logits(logits, target)
            if not torch.isfinite(value):
                raise ArithmeticError("Numerical error")
            value.backward()
            opt.step()
            steps += 1
            n += len(ids)
            loss += value.item() * len(ids)
            error += float((logits.detach().sigmoid() - target).square().mean()) * len(
                ids
            )
        progress.append(
            dict(
                epoch=i + 1,
                steps=steps,
                images=n,
                seconds=monotonic() - t,
                mean_bce=loss / n,
                mean_squared_error=error / n,
                order=trace.hexdigest(),
            )
        )
        print(progress[-1], flush=True)
    return model.eval().requires_grad_(False), progress


def main(pin):
    tick = s.begin("fit")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    spec = s.base.read("pairs", pin)
    assert spec["fitting"] == 649
    bound = s.bind(
        s.base.path("pairs"),
        s.base.R / "pairs.py",
        s.base.R / "draw.py",
        draw.FONT,
        s.R / "prints.py",
        s.R / "fit.py",
    )
    start = monotonic()
    table, inputs, page = signals(spec)
    seconds = monotonic() - start
    model, progress = fit(table)
    assert all(e["images"] == 7788 for e in progress)
    if s.WEIGHTS.exists():
        raise FileExistsError(s.WEIGHTS)
    raw = save(model.state_dict())
    sig = c.install(s.WEIGHTS, lambda fp: fp.write(raw))
    count = sum(p.numel() for p in model.parameters())
    other = layer.Model.load(s.WEIGHTS, sig)
    assert other.read(page) == model.read(page)
    for parameter in model.parameters():
        assert torch.isfinite(parameter).all()
    s.publish(
        "fit",
        tick,
        bound,
        course=pin,
        seed=s.SEED,
        inputs=inputs,
        preparation_s=seconds,
        parameters=count,
        weights=sig,
        bytes=len(raw),
        epochs=progress,
        updates=sum(p["steps"] for p in progress),
        replay=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
