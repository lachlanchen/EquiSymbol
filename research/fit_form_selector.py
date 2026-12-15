"""Two matched fits of the anonymous illustration reader on a single GPU."""

from __future__ import annotations

import math
import json
from pathlib import Path
import os
from time import perf_counter
import sys

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file, load_file

from research import prepare_form_selector as data
from research.chronicle_requests import assert_hash
from research.chronicle_sources import save
from radial import form_selector as net, form_order as paths
from radial.stream_shelf import file_hash

BATCH = 96
POOL = BATCH * 32
EPOCHS = 6
RATE = 0.00075
N = data.N
STEPS = EPOCHS * N // BATCH
MODES = ("independent", "joint")
FILES = (
    Path(__file__),
    Path("radial/form_ink.py"),
    Path("radial/form_selector.py"),
    Path("radial/form_order.py"),
    Path("research/prepare_form_selector.py"),
    data.SEAL,
)
CHECKPOINT = Path("models/chronicle")
assert STEPS == 24576 and N % POOL == 0


def grid(sizes, epoch):
    rng = np.random.default_rng(data.SEED + epoch)
    rows = np.argsort(sizes, kind="stable").reshape(-1, POOL)
    batches = rng.permuted(rows, axis=1).reshape(-1, BATCH)
    rng.shuffle(batches, axis=0)
    assert np.array_equal(np.sort(batches.ravel()), np.arange(len(sizes)))
    choices = np.array([0] * 14 + list(range(1, 7)))
    aug = rng.choice(choices, (len(batches), BATCH))
    width = ((sizes[batches].max(1).astype(np.int32) + 7) // 8) * 8
    return batches, aug, width.tolist()


def lr(step):
    if not 1 <= step <= STEPS:
        raise ValueError("step")
    if step <= 800:
        return RATE * step / 800
    return RATE * (0.05 + 0.95 * (1 + math.cos(math.pi * (step - 800) / (STEPS - 800))) / 2)


def packed(x):
    p = net.average_ink(x).reshape(-1, 1, 16, 16)
    w = F.pad(p, (1, 1, 1, 1))
    variants = [p]
    for u, v in ((0, 1), (2, 1), (1, 0), (1, 2)):
        variants.append((p * 0.44 + w[:, :, u : u + 16, v : v + 16] * 0.56) * 0.94)

    def thick(q):
        return F.max_pool2d(q, 3, stride=1, padding=1)

    variants.extend((0.77 * p + 0.23 * thick(p), 0.76 * p - 0.24 * thick(-p)))
    return torch.stack(variants, 0).flatten(2)


class Lectures:
    def __init__(self, device, path):
        def tensor(k, dtype=torch.long):
            return torch.as_tensor(z[k], device=device, dtype=dtype)

        with np.load(path, allow_pickle=False) as z:
            self.sizes = z["counts"]
            self.cells = tensor("cells", torch.int32)
            self.counts = tensor("counts")
            self.high = tensor("available", torch.float32)
            self.p = tensor("position")
            self.answers = tensor("actions")
            self.ranks = tensor("ranks")
            self.atlas = packed(tensor("palette", torch.uint8))
            self.headers = packed(tensor("headers", torch.uint8))
        self.plan = torch.as_tensor(paths.incidence(), device=device)
        self.device = device
        assert len(self.sizes) == N + data.DEV and self.cells.size(1) == net.MAXLEN

    def epoch(self, j):
        batch, aug, width = grid(self.sizes[:N], j)
        return (
            torch.as_tensor(batch, device=self.device),
            torch.as_tensor(aug, device=self.device),
            width,
        )

    def fetch(self, batch, jitter, end):
        stream = self.cells[:, :end].index_select(0, batch)
        if jitter is None:
            x = self.atlas[0, stream]
            headers = self.headers[0]
        else:
            x = self.atlas[jitter[:, None], stream]
            headers = self.headers.index_select(0, jitter)
        return (x, self.counts[batch], headers, self.high[batch]), (
            self.p[batch],
            self.answers[batch],
            self.ranks[batch],
        )


@torch.inference_mode()
def evaluate(model, ds, joint):
    model.eval()
    marks = []
    clock = perf_counter()
    for i in range(N, N + data.DEV, 64):
        stop = min(i + 64, N + data.DEV)
        b = torch.arange(i, stop, device=ds.device)
        x, y = ds.fetch(b, None, int(ds.sizes[i:stop].max()))
        p, s = model(*x)
        head, cost = net.loss(p, s, *y, ds.plan, joint)
        ok = p.argmax(-1) == y[0]
        hit = ((s.argmax(-1) == y[1]) | (y[1] < 0)).all(-1)
        joint_hit = (F.log_softmax(s, -1).flatten(1) @ ds.plan.T).argmax(1) == y[2]
        marks.append(
            torch.stack(
                (
                    head,
                    cost,
                    ok.float().mean(),
                    hit.float().mean(),
                    joint_hit.float().mean(),
                    (ok & hit).float().mean(),
                    (ok & joint_hit).float().mean(),
                )
            )
        )
    stats = torch.stack(marks).mean(0).tolist()
    model.train()
    return dict(
        zip(("head_loss", "order_loss", "head", "greedy", "legal", "both_greedy", "both_legal"), stats),
        seconds=perf_counter() - clock,
    )


def restore(mode, pin):
    if mode not in MODES:
        raise ValueError(mode)
    path = CHECKPOINT / mode
    assert_hash(path / "fit.json", pin)
    info = json.loads((path / "fit.json").read_bytes())
    if info["updates"] != STEPS or info["mode"] != mode or info["steps_saved"] != STEPS:
        raise ValueError("Need the terminal configuration")
    for f, sig in info["files"].items():
        assert_hash(Path(f), sig)
    assert_hash(path / "reader.safetensors", info["reader"])
    model = net.Selector()
    model.load_state_dict(load_file(path / "reader.safetensors"), strict=True)
    return model.eval().requires_grad_(False)


def fit(mode, sha, recovery=None):
    start = perf_counter()
    if not __debug__ or mode not in MODES or torch.cuda.device_count() != 1:
        raise ValueError("One consumer GPU and one specified objective")
    path = CHECKPOINT / mode
    if (path / "fit.json").exists():
        raise FileExistsError(path)
    receipt = data.inputs(sha)
    torch.set_num_threads(1)
    prop = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(0.65, (16 << 30) / prop.total_memory), 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(data.SEED)
    device = torch.device("cuda:0")
    model = net.Selector()
    n = sum(p.numel() for p in model.parameters())
    assert n == 476098
    work = data.HERE / mode
    work.mkdir(parents=True, exist_ok=bool(recovery))
    path.mkdir(parents=True, exist_ok=bool(recovery))
    files = {str(p): file_hash(p) for p in FILES}
    check = work / "initial.safetensors"
    if not recovery:
        save_file(model.state_dict(), check)
    state = file_hash(check)
    for k, v in load_file(check).items():
        assert torch.equal(model.state_dict()[k], v)
    model.to(device)
    optim = torch.optim.AdamW(
        model.parameters(), lr=RATE, betas=(0.9, 0.98), weight_decay=0.02, fused=True
    )
    ds = Lectures(device, data.DATA)
    checkpoint = work / "last.pt"
    history = []
    prev = 0
    if recovery:
        assert_hash(checkpoint, recovery)
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        assert saved["sha"] == sha and saved["mode"] == mode and saved["files"] == files
        model.load_state_dict(saved["model"], strict=True)
        optim.load_state_dict(saved["optimizer"])
        history = saved["history"]
        prev = saved["prior"]
        del saved
    print("starting", mode, prop.name, n, state, len(history), perf_counter() - start, flush=True)
    joint = mode == "joint"
    for epoch in range(len(history), EPOCHS):
        start_epoch = perf_counter()
        xs, aug, widths = ds.epoch(epoch)
        log = []
        running = []
        for i, end in enumerate(widths):
            step = (epoch * N) // BATCH + i + 1
            inputs, targets = ds.fetch(xs[i], aug[i], end)
            optim.param_groups[0]["lr"] = lr(step)
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p, s = model(*inputs)
            h, k = net.loss(p, s, *targets, ds.plan, joint)
            (h + k).backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            running.append(torch.stack((h.detach(), k.detach(), grad)))
            if step % 256 == 0:
                seg = torch.stack(running)
                summary = seg.mean(0).tolist()
                assert (
                    all(math.isfinite(z) for z in summary)
                    and torch.cuda.max_memory_allocated() <= 16 << 30
                )
                log.append(
                    dict(
                        step=step,
                        seconds=perf_counter() - start_epoch,
                        head=summary[0],
                        order=summary[1],
                        norm=summary[2],
                    )
                )
                running = []
                print(
                    step,
                    *[round(v, 6) for v in summary],
                    round(perf_counter() - start_epoch, 1),
                    flush=True,
                )
        score = evaluate(model, ds, joint)
        assert all(math.isfinite(v) for v in score.values())
        history.append(
            dict(epoch=epoch + 1, curve=log, development=score, seconds=perf_counter() - start_epoch)
        )
        tmp = work / "recovery.pt"
        torch.save(
            dict(
                sha=sha,
                mode=mode,
                files=files,
                history=history,
                prior=prev + (perf_counter() - start),
                model=model.state_dict(),
                optimizer=optim.state_dict(),
            ),
            tmp,
        )
        os.replace(tmp, checkpoint)
        print("epoch", epoch + 1, score, "recovery", file_hash(checkpoint), flush=True)
    assert len(history) == EPOCHS
    weights = path / "reader.safetensors"
    save_file({k: v.cpu() for k, v in model.state_dict().items()}, weights)
    for k, v in load_file(weights).items():
        assert torch.equal(model.state_dict()[k].cpu(), v)
    assert history[-1]["curve"][-1]["step"] == STEPS
    for f, pin in files.items():
        assert_hash(Path(f), pin)
    r = dict(
        mode=mode,
        initial=state,
        bindings=sha,
        files=files,
        reader=file_hash(weights),
        bytes=weights.stat().st_size,
        learned=n,
        updates=STEPS,
        steps_saved=STEPS,
        epochs=history,
        examples=EPOCHS * N,
        question_cells=receipt["total_cells"] * EPOCHS,
        wall_s=prev + perf_counter() - start,
        gpu_peak=torch.cuda.max_memory_allocated(),
        device=prop.name,
        gpu_id=str(getattr(prop, "uuid", "")),
        torch_version=str(torch.__version__),
        seed=data.SEED,
    )
    save(path / "fit.json", r)
    print("verified", file_hash(path / "fit.json"), r["reader"], r["wall_s"], r["gpu_peak"], flush=True)


if __name__ == "__main__":
    fit(*sys.argv[1:])
