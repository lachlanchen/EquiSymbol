"""Train one registered page reader from scratch with a final-state receipt."""

from __future__ import annotations
from pathlib import Path
from hashlib import sha256
import math
import os
import sys
import time
import cv2
import torch
from torch.nn import functional as F
import numpy as np
from safetensors.torch import save_file, load_file

from research.stream_runtime import job
from research.stream_legend import sha, read, write
from research.prepare_stream_entry_fit import TEACH, KIT, PLAN, SUBSET
from research.stream_entry_inventory import PUBLIC
from radial.stream_entry_vision import Locator, WordReader, parameters, BINS, TEMP

SCHEDULE = PUBLIC / "schedule.json"
STORE = SUBSET / "weights"
ARMS = ("locator", "free", "balanced")
LOCATOR = dict(batch=8, steps=6000, rate=0.0017, seed=74819)
MATCHER = dict(batch=128, steps=8000, rate=0.0014, seed=84567)
CODE = (
    "radial/stream_entry_pixels.py",
    "radial/stream_entry_vision.py",
    "research/prepare_stream_entry_fit.py",
    "research/train_stream_entries.py",
    "research/stream_runtime.py",
    "research/vision_paths.py",
)


def weights(arm):
    return STORE / (arm + ".safetensors")


def receipt(arm):
    return PUBLIC / ("trained-" + arm + ".json")


def check_host():
    cg = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    q, c = map(int, (cg / "cpu.max").read_text().split())
    if (
        not __debug__
        or int((cg / "memory.max").read_text()) > 16 * 2**30
        or q > c * 2
        or int((cg / "memory.swap.max").read_text())
        or os.getenv("CUDA_VISIBLE_DEVICES") not in ("0", "1")
    ):
        raise ValueError("Run in the restricted training service")
    cv2.setNumThreads(1)
    return cg


def costs(start, cg):
    rss = int((cg / "memory.peak").read_text())
    swap = int((cg / "memory.swap.peak").read_text())
    used = torch.cuda.max_memory_allocated()
    assert used <= 16 * 2**30 and rss <= 16 * 2**30 and swap == 0
    return dict(
        seconds=time.perf_counter() - start,
        cpu_seconds=time.process_time(),
        memory_peak=rss,
        swap=swap,
        device=torch.cuda.get_device_name(),
        allocated=used,
        reserved=torch.cuda.max_memory_reserved(),
    )


def network(arm):
    return Locator() if arm == "locator" else WordReader(arm)


def pixels(model):
    h = sha256()
    for name, w in model.state_dict().items():
        h.update(name.encode())
        h.update(w.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def code():
    return {s: sha(s) for s in CODE}


def schedule(pin):
    assert not SCHEDULE.exists() and sha(TEACH) == pin
    data = read(TEACH)
    assert sha(PLAN) == data["policy"]
    sources = code()
    assert (
        sources[CODE[0]] == data["pixels"]
        and sources[CODE[1]] == data["model"]
        and sources[CODE[2]] == data["source"]
    )
    assert all(sha(KIT / k) == v for k, v in data["files"].items())
    arch = {}
    for arm in ARMS:
        spec = LOCATOR if arm == "locator" else MATCHER
        torch.manual_seed(spec["seed"])
        m = network(arm)
        arch[arm] = dict(**spec, learned=parameters(m), initial=pixels(m))
    write(
        SCHEDULE,
        dict(
            teaching=pin,
            optimizer="AdamW",
            decay=0.02,
            plateau="none",
            warmup=300,
            cosine_end=0.06,
            version=torch.__version__,
            sources=sources,
            models=arch,
        ),
    )
    print(arch)


def uniform(n, low, high, device):
    return torch.rand(n, device=device) * (high - low) + low


def degrade(x, extent, rotation=0.0):
    # x is ink, floating point in [0,1]. Forward mapping from the old unit square.
    n = x.size(0)
    d = x.device
    jit = torch.rand(n, 5, device=d) * 2 - 1
    sx = 1 + extent[0] * jit[:, 0]
    sy = 1 + extent[1] * jit[:, 1]
    tx = extent[2] * jit[:, 2]
    ty = extent[3] * jit[:, 3]
    shear = rotation * jit[:, 4]
    ax = (1 - 2 * tx) / sx - 1
    ay = (1 - 2 * ty - shear * (1 - 2 * tx) / sx) / sy - 1
    theta = torch.stack((1 / sx, 0 * sx, ax, -shear / (sx * sy), 1 / sy, ay), dim=1).reshape(-1, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    z = F.grid_sample(x, grid, align_corners=False)
    blur = F.avg_pool2d(z, 3, stride=1, padding=1)
    scale = uniform((n, 1, 1, 1), 0.0, 0.45, d)
    alpha = uniform((n, 1, 1, 1), 0.70, 1.25, d)
    z = alpha * (z + scale * (blur - z))
    return (z + torch.randn_like(z) * 0.016).clamp(0, 1), torch.stack((sx, sy, tx, ty), dim=1)


def rotate_boxes(boxes, affine):
    sx, sy, tx, ty = affine.unbind(dim=-1)
    scale = torch.stack((sx, sy), dim=1).repeat(1, 4)
    offset = torch.stack((tx, ty), dim=1).repeat(1, 4)
    return boxes * scale[:, None] + offset[:, None]


def targets(boxes):
    valid = (boxes[:, :, 0] >= 0) & (boxes[:, :, 1] >= 0) & (boxes[:, :, 1] < 0.99)
    pos = boxes[:, :, 1] + 0.0075
    anchor = (pos * BINS).floor().long().clamp(0, BINS - 1)
    index = torch.arange(BINS, device=boxes.device)
    dif = (index[None, :, None] - anchor[:, None, :]).abs()
    gap, k = dif.masked_fill(~valid[:, None, :], BINS).min(2)
    goal = torch.exp(-0.5 * gap.float().square())
    actual = boxes.gather(1, k[:, :, None].expand(-1, -1, 8))
    return goal, gap == 0, actual


def detect_loss(logits, out, boxes, units):
    goal, where, actual = targets(boxes)
    p = logits.sigmoid()
    error = torch.where(
        where, F.softplus(-logits) * (1 - p) ** 2, F.softplus(logits) * p**2 * (1 - goal) ** 4
    )
    norm = where.sum().clamp_min(1)
    center = error.sum() / norm
    cost = F.smooth_l1_loss(out / units, actual / units, beta=0.3, reduction="none").mean(2)
    rect = (where * cost).sum() / norm
    return center + 6 * rect, torch.stack((center.detach(), rect.detach()))


def loss_words(z, logits, labels):
    """Identify every matching word, including duplicate training class IDs."""
    n = labels.size(0)
    equal = (labels[:, None, :] == labels[None, :, :]).all(-1)
    target = equal.float() / equal.sum(-1, keepdim=True)
    pair = (z[:n] @ z[n:].T) / TEMP
    contrast = (F.cross_entropy(pair, target) + F.cross_entropy(pair.T, target)) * 0.5
    truth = labels.repeat(2, 1)
    ce = F.cross_entropy(logits.transpose(1, 2), truth, reduction="none")
    w = torch.where(truth != 0, 1.0, 0.15)
    symbols = (ce * w).sum() / w.sum()
    return contrast + 1.25 * symbols, torch.stack([contrast.detach(), symbols.detach()])


def corpus(arm, pin, device):
    if sha(SCHEDULE) != pin:
        raise ValueError("Unrecognized schedule")
    r = read(SCHEDULE)
    assert r["sources"] == code() and sha(TEACH) == r["teaching"]
    inputs = read(TEACH)
    fields = ("pages", "boxes") if arm == "locator" else ("heads", "queries", "labels")
    tensors = []
    for field in fields:
        f = KIT / (field + ".npy")
        assert sha(f) == inputs["files"][f.name]
        tensors.append(torch.from_numpy(np.load(f, allow_pickle=False)).to(device))
    return tensors


def update(m, data, step, n, arm):
    dev = data[0].device
    idx = torch.randint(len(data[0]), (n,), device=dev)
    if arm == "locator":
        x, c = data
        imgs = (255 - x[idx]).float().unsqueeze(1) / 255
        aug, affine = degrade(imgs, (0.035, 0.022, 0.024, 0.019))
        boxes = rotate_boxes(c[idx], affine)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            z, coords = m(aug.contiguous(memory_format=torch.channels_last))
        return detect_loss(z, coords, boxes, m.units)
    x, y, labels = data
    rng = torch.randint(y.size(1), (n,), device=dev)
    left = x[idx, torch.randint(x.size(1), (n,), device=dev)]
    right = y[idx, rng]
    inp = torch.cat((left, right)).unsqueeze(1).float() / 255.0
    aug, _ = degrade(inp, (0.05, 0.10, 0.016, 0.055), rotation=0.10)
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        embed, scores = m(aug.contiguous(memory_format=torch.channels_last))
    return loss_words(embed, scores, labels[idx])


def fit(arm, pin):
    start = time.perf_counter()
    assert arm in ARMS and sha(SCHEDULE) == pin
    cg = check_host()
    record = read(SCHEDULE)
    spec = record["models"][arm]
    path = weights(arm)
    assert not path.exists() and not receipt(arm).exists()
    STORE.mkdir(exist_ok=True, parents=True)
    with job(0.56) as run:
        torch.manual_seed(spec["seed"])
        model = network(arm)
        assert pixels(model) == spec["initial"]
        model.to(run.device)
        # Preserve the common initialization of all paired features.
        for layer in model.modules():
            if isinstance(layer, torch.nn.Conv2d):
                layer.to(memory_format=torch.channels_last)
        data = corpus(arm, pin, run.device)
        opt = torch.optim.AdamW(
            model.parameters(), lr=spec["rate"], weight_decay=record["decay"], fused=True
        )
        torch.set_float32_matmul_precision("high")
        report = []
        mark = time.perf_counter()
        sums = torch.zeros(3, device=run.device)
        n = 0
        for t in range(1, spec["steps"] + 1):
            elapsed = max(0, (t - record["warmup"]) / (spec["steps"] - record["warmup"]))
            lr = (
                spec["rate"] * min(1, t / record["warmup"]) * (0.53 + 0.47 * math.cos(math.pi * elapsed))
            )
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss, sub = update(model, data, t, spec["batch"], arm)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sums[:2] += sub
            sums[2] += norm
            n += 1
            if t == 1 or t % 250 == 0 or t == spec["steps"]:
                values = (sums / n).tolist()
                if not all(map(math.isfinite, values)):
                    raise ValueError("Diverged")
                elapsed = time.perf_counter() - mark
                report.append(
                    dict(
                        step=t,
                        seconds=elapsed,
                        learning_rate=lr,
                        window=n,
                        contrast_or_peak=values[0],
                        symbol_or_box=values[1],
                        gradient=values[2],
                    )
                )
                print(arm, t, [round(x, 5) for x in values], round(elapsed, 2), flush=True)
                sums.zero_()
                n = 0
        torch.cuda.synchronize()
        seconds = time.perf_counter() - mark
        model.eval()
        save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(path))
        blank = network(arm)
        blank.load_state_dict(load_file(str(path)))
        assert pixels(blank) == pixels(model)
        budget = costs(start, cg)
        item = dict(
            arm=arm,
            schedule=pin,
            spec=spec,
            weights=sha(path),
            state_bytes=path.stat().st_size,
            updates=spec["steps"],
            exposures=spec["steps"] * spec["batch"],
            train_seconds=seconds,
            cost=budget,
            history=report,
        )
    write(receipt(arm), item)
    print("sealed", arm, sha(receipt(arm)), budget, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "schedule":
        schedule(sys.argv[2])
    else:
        fit(*sys.argv[1:])
