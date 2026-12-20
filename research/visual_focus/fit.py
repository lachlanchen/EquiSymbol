"""Fit the question-side optical pointer on a single GPU, without a language trunk."""

from __future__ import annotations
import math
import sys
import numpy as np
import torch
from safetensors.torch import load_file, save
from research.visual_dialogue import device, common as c
from equisymbol.visual_dialogue import fovea as f
from . import prepare, alphabet, choose as d

FIT = d.E / "fit.json"
LOG = d.E / "updates.jsonl.gz"
WEIGHTS = d.W / "point.safetensors"
METHOD = d.E / "method.md"
BATCH = 32
EPOCHS = 16
STEPS = 24576 * EPOCHS // BATCH
EXTRAS = [d.R / "fit.py", c.M / "fovea.py", *device.DEVICE_CODE]


def pins(method, training, abc):
    c.check(METHOD, method)
    tr = c.read(prepare.PUBLIC, training)
    ref = c.read(alphabet.ALPHABET, abc)
    assert ref["source"] == tr["source"]
    if tr["bindings"] != prepare.pins(tr["source"]) or ref["bindings"] != alphabet.pins(
        ref["source"]
    ):
        raise ValueError("Mismatched fitting sources")
    files = {
        **tr["bindings"],
        **ref["bindings"],
        **c.pins(EXTRAS),
        str(METHOD): method,
        str(prepare.PUBLIC): training,
        str(alphabet.ALPHABET): abc,
    }
    c.verify(files)
    return files


def rate(i):
    if not 1 <= i <= STEPS:
        raise ValueError("Invalid step")
    if i <= 512:
        return 0.002 * i / 512
    return 0.00005 + 0.00195 * (1 + math.cos(math.pi * (i - 512) / (STEPS - 512))) * 0.5


class PhotoBatch:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.wh = data["wh"]
            self.targets = data["centres"]
            raw = data["raw"]
            ptr = data["offsets"]
        assert len(self.wh) == len(self.targets) == len(ptr) - 1
        assert ptr[0] == 0 and ptr[-1] == len(raw) and int(np.diff(ptr).min()) > 0
        self.planes = []
        for (w, h), b, e in zip((self.wh + 1) // 2, ptr[:-1], ptr[1:], strict=True):
            self.planes.append(raw[b:e].reshape(h, w))

    def draw(self, ids, rng, device):
        positions = self.targets[ids].copy()
        move = rng.integers(0, 8, (len(ids), 2), dtype=np.int32)
        size = self.wh[ids] + move * 2
        positions += np.where(positions >= 0, move * 2, 0)
        w, h = ((size.max(0) + 31) // 32) * 16
        grid = np.zeros((len(ids), 1, h, w), np.uint8)
        for i, j in enumerate(ids):
            x, y = move[i]
            page = self.planes[j]
            height, width = page.shape
            grid[i, 0, y : y + height, x : x + width] = page
        pixels = torch.from_numpy(grid).to(device, dtype=torch.float32)
        contrast = rng.uniform(0.72, 1.1, size=(len(ids), 1, 1, 1)).astype(np.float32)
        pixels.mul_(torch.from_numpy(contrast / 255).to(device)).clamp_(0.0, 1.0)
        return (
            pixels,
            torch.from_numpy(size).to(device),
            torch.from_numpy(positions).to(device),
        )


def train(data, run):
    rng = np.random.default_rng(d.SEED)
    torch.manual_seed(d.SEED)
    model = f.PointNet().to(run.device, memory_format=torch.channels_last)
    optim = torch.optim.AdamW(
        model.parameters(), lr=rate(1), betas=(0.9, 0.99), weight_decay=0.02, fused=True
    )
    start = device.tick()
    t = 0
    log = []
    for epoch in range(EPOCHS):
        order = rng.permutation(len(data.planes)).reshape(-1, BATCH)
        for ids in order:
            t += 1
            pixel, wh, centres = data.draw(ids, rng, run.device)
            lr = rate(t)
            optim.param_groups[0]["lr"] = lr
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                scores, locations = model(pixel, wh)
            objective, ce, huber = f.loss(
                scores, locations, centres, pixel.size(-1) // 4
            )
            objective.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2.0, error_if_nonfinite=True
            )
            optim.step()
            loss, cell, offset, gn = torch.stack(
                (objective.detach(), ce, huber, norm)
            ).tolist()
            if not all(math.isfinite(x) for x in (loss, cell, offset, gn)):
                raise ArithmeticError(f"Nonfinite update {t}")
            log.append(
                dict(
                    epoch=epoch + 1,
                    step=t,
                    ids=ids.tolist(),
                    lr=lr,
                    loss=loss,
                    cell=cell,
                    offset=offset,
                    norm=gn,
                )
            )
            if t % 128 == 0 or t == 1:
                print(
                    "fit",
                    t,
                    round(loss, 6),
                    round(cell, 6),
                    round(offset, 6),
                    round(gn, 5),
                    torch.cuda.max_memory_allocated(),
                    round(device.tick() - start, 2),
                    flush=True,
                )
            if torch.cuda.max_memory_allocated() > 19 * device.GIB:
                raise MemoryError("Allocation limit")
    assert t == STEPS
    for epoch in range(EPOCHS):
        each = [j for r in log if r["epoch"] == epoch + 1 for j in r["ids"]]
        assert sorted(each) == list(range(24576))
    elapsed = device.tick() - start
    params = sum(p.numel() for p in model.parameters())
    model.eval().cpu()
    state = {k: v.detach().contiguous() for k, v in model.state_dict().items()}
    assert all(torch.isfinite(v).all() for v in state.values())
    weights = c.install(WEIGHTS, lambda out: out.write(save(state)))
    restored = f.PointNet().eval()
    restored.load_state_dict(load_file(c.check(WEIGHTS, weights)), strict=True)
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in state.items())
    return dict(
        steps=t,
        exposures=t * BATCH,
        epochs=EPOCHS,
        parameters=params,
        weights=weights,
        bytes=WEIGHTS.stat().st_size,
        updates=c.rows(LOG, log),
        elapsed_s=elapsed,
        first_mean=float(np.mean([r["loss"] for r in log[:256]])),
        last_mean=float(np.mean([r["loss"] for r in log[-256:]])),
    )


def fit(method, training, abc):
    clock = c.start()
    files = pins(method, training, abc)
    if any(p.exists() for p in (WEIGHTS, LOG, FIT)):
        raise FileExistsError("Retain the earlier fit")
    meta = prepare.verify(training)
    data = PhotoBatch(prepare.GRID)
    assert len(data.planes) == meta["rows"] == 24576
    with device.job(0.76) as run:
        assert len(run.gpus) == 1
        a = device.energy(run.gpus)
        logs = train(data, run)
        b = device.energy(run.gpus)
        usage = dict(
            initial=a,
            final=b,
            joules=device.difference(a, b),
            peak=torch.cuda.max_memory_allocated(),
            device=torch.cuda.get_device_name(),
        )
    result = dict(
        bindings=files,
        method=method,
        training=training,
        alphabet=abc,
        source=meta["source"],
        seed=d.SEED,
        torch_version=str(torch.__version__),
        numpy=np.__version__,
        **logs,
        usage=usage,
        cost=c.cost(clock),
    )
    print("sealed", c.save(FIT, result), logs, result["cost"], flush=True)


def verify(pin):
    p = c.read(FIT, pin)
    if (
        p["bindings"] != pins(p["method"], p["training"], p["alphabet"])
        or p["steps"] != STEPS
        or p["source"] != c.read(prepare.PUBLIC, p["training"])["source"]
    ):
        raise ValueError("Unbound fit")
    c.check(LOG, p["updates"])
    c.check(WEIGHTS, p["weights"])
    return p


if __name__ == "__main__":
    fit(*sys.argv[1:])
