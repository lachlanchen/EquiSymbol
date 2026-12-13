"""Matched single-GPU recognition fits. Only original training rows can reach this program."""

from __future__ import annotations

from hashlib import sha256
import math
import os
import resource
import sys
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from radial.stream_brush import Brush, GROUP, WIDTHS
from research.stream_brush_data import PUBLIC, LOCAL, SOURCES, DATA, verified, read, write, sha
from research.stream_runtime import atomic_state, job
from research.train_stream_sign import mesh


PLAN = PUBLIC / "plan.md"
VERIFIED = PUBLIC / "verification.json"
DIGEST = "ea339cf7a9371748cb218ad973b2b5265bd0ba1293c8c8df434c7762e6da5264"
READY = "36a48eacc25d9b2bba42df864021d141d89a5779d78d47d4c5db513ea00f0036"
RECOUNT = "fa28131b2c9c270659f37151a513d6245682dffb5c7536dbb488f23dcee504c9"
SEED = 73619
STEPS = 49152
SIZES = (192, 64, 64, 32, 64)
BALANCE = 32
SINGLE = sum(SIZES) + BALANCE
GROUPS = 64
TOTAL = SINGLE + GROUPS
METHODS = ("direct", "nested")
CORE = (
    "radial/stream_brush.py",
    "radial/glyph_line.py",
    "radial/glyph_pixels.py",
    "radial/glyph_sign.py",
    "research/train_stream_sign.py",
    "research/stream_runtime.py",
    "research/train_stream_brush.py",
)


def lock(plan):
    if (
        not __debug__
        or plan != DIGEST
        or sha(PLAN) != DIGEST
        or sha(DATA) != READY
        or sha(VERIFIED) != RECOUNT
        or read(VERIFIED)["inventory"] != READY
    ):
        raise ValueError("Unverified acquisition")
    return {str(p): sha(p) for p in [DATA, VERIFIED, PLAN, *CORE]}


def path(method):
    if method not in METHODS:
        raise ValueError("Expected direct or nested")
    return LOCAL / (method + ".safetensors"), PUBLIC / (method + ".json")


def cycles(rng, values, n):
    v = np.asarray(values, dtype=np.int32)
    if not len(v):
        raise ValueError("Empty group")
    draws = np.empty(n, dtype=np.int32)
    for j in range(0, n, len(v)):
        draws[j : j + len(v)] = rng.permutation(v)[: min(n - j, len(v))]
    return draws


def order(groups, y, n):
    rng = np.random.Generator(np.random.PCG64(SEED + 1))
    ids = np.empty((n, SINGLE + 4 * GROUPS), dtype=np.int32)
    k = 0
    for source, m in zip(SOURCES, SIZES, strict=True):
        ids[:, k : k + m] = cycles(rng, groups[source], n * m).reshape(n, m)
        k += m
    mass = np.bincount(y)[y] ** (-0.5)
    ids[:, k:SINGLE] = rng.choice(len(y), size=(n, BALANCE), p=mass / mass.sum())
    ids[:, SINGLE:] = rng.integers(len(y), size=(n, 4 * GROUPS), dtype=np.int32)
    return ids


def contrast(images):
    """Combine four images per proposal. The first two suffice for a row or a column."""
    if images.ndim != 4 or images.shape[1:] != (4, 48, 48):
        raise ValueError("Four original fields")
    n = len(images)
    p = F.interpolate(images, (24, 24), mode="bilinear", align_corners=False)
    a, b, c, d = p.unbind(1)
    pair = torch.cat((a, b), 2)
    col = torch.cat((a, b), 1)
    block = torch.cat((pair, torch.cat((c, d), 2)), 1)
    kinds = (torch.arange(n, device=images.device) % 3).view(n, 1, 1)
    line = F.pad(pair, (0, 0, 12, 12))
    stack = F.pad(col, (12, 12, 0, 0))
    return torch.where(kinds == 0, line, torch.where(kinds == 1, stack, block))


def jitter(ink, grid):
    n = len(ink)
    p = torch.rand(17, n, device=ink.device)
    v = p * 2 - 1
    r = p[0].sqrt()
    theta = v[1] * r * 0.22
    a = 1 + v[2] * r * 0.16
    b = 1 + v[3] * r * 0.16
    ty = theta.sin()
    tx = theta.cos()
    transform = torch.stack(
        [
            a * tx,
            v[4] * r * 0.11 + b * ty,
            v[5] * r * 0.11,
            v[6] * r * 0.13 - a * ty,
            b * tx,
            v[7] * r * 0.11,
        ],
        dim=1,
    )
    g = (transform.view(-1, 2, 3) @ grid).view(n, 2, 48, 48)
    local = torch.randn((n, 2, 4, 4), device=ink.device)
    warp = F.interpolate(local, (48, 48), mode="bilinear", align_corners=False)
    g = g + warp * (0.044 * p[8].square()).view(n, 1, 1, 1)
    x = F.grid_sample(ink, g.permute(0, 2, 3, 1), align_corners=False)
    thick = F.max_pool2d(x, 3, stride=1, padding=1)
    thin = -F.max_pool2d(-x, 3, stride=1, padding=1)
    weight = v[9].view(n, 1, 1, 1)
    x = x + weight.clamp_min(0) * 0.86 * (thick - x) + (-weight).clamp_min(0) * 0.54 * (thin - x)
    x = x + (F.avg_pool2d(x, 3, stride=1, padding=1) - x) * (0.67 * p[10].square()).view(n, 1, 1, 1)
    x = x * (1 + 0.25 * v[11].view(n, 1, 1, 1)) + 0.045 * v[12].view(n, 1, 1, 1)
    x = x + (0.09 * p[13]).view(n, 1, 1, 1) * torch.randn_like(x)
    x = x * torch.where(
        torch.rand_like(x) < (0.055 * p[14].pow(4)).view(n, 1, 1, 1), p[15].view(n, 1, 1, 1), 1.0
    )
    return torch.where(p[16].view(n, 1, 1, 1) < 0.12, ink, x.clamp_(0, 1)).contiguous(
        memory_format=torch.channels_last
    )


class Data:
    def __init__(self, device):
        labels, rows, tiles = verified(READY)
        self.classes = len(labels)
        assert self.classes == 24956 and len(rows) == 488508
        groups = {k: [] for k in SOURCES}
        for i, r in enumerate(rows):
            groups[r["origin"]].append(i)
        y = np.array([[r["label"], r["style"]] for r in rows], dtype=np.int64)
        assert y.min() >= 0 and y[:, 0].max() < self.classes and y[:, 1].max() < GROUP
        schedule = order(groups, y[:, 0], STEPS)
        self.counts = {}
        times = np.bincount(schedule[:, :SINGLE].reshape(-1), minlength=len(y))
        for k, m in groups.items():
            self.counts[k] = dict(
                n=len(m),
                seen=int((times[m] > 0).sum()),
                total=int(times[m].sum()),
                minimum=int(times[m].min()),
                maximum=int(times[m].max()),
            )
        assert times.min() >= 1
        self.digest = sha256(schedule.tobytes()).hexdigest()
        self.order = torch.from_numpy(schedule).to(device)
        self.labels = torch.from_numpy(y).to(device)
        idx = np.asarray([r["i"] for r in rows[len(tiles[0]) :]]) - len(tiles[0])
        self.layout = torch.from_numpy(np.concatenate([tiles[0], tiles[1][idx]], 0)).to(device)
        self.grid = mesh(device)
        self.group_class = torch.full((GROUPS,), GROUP, dtype=torch.long, device=device)
        assert len(self.layout) == len(y)

    def draw(self, i):
        k = self.order[i]
        batch = self.layout[k].float() / 255
        multi = contrast(batch[SINGLE:].view(GROUPS, 4, 48, 48))
        values = torch.cat([batch[:SINGLE], multi])[:, None]
        labels = self.labels[k[:SINGLE]]
        return jitter(values, self.grid), labels[:, 0], torch.cat([labels[:, 1], self.group_class])


def objective(net, x, y, k, method):
    z, labels = net.features(x)
    c = F.cross_entropy(labels, k)
    widths = WIDTHS if method == "nested" else (128,)
    costs = []
    for d in widths:
        logits = net.logits(z[: len(y)], d)
        costs.append(F.cross_entropy(logits, y))
    mean = sum(costs) / len(costs)
    return mean + 0.25 * c, torch.stack(
        [mean.detach(), c.detach(), (logits.detach().argmax(-1) == y).float().mean()]
    )


def rate(i):
    return 0.0024 * min(i / 1024, 0.52 + 0.48 * math.cos(max(i - 1024, 0) * math.pi / (STEPS - 1024)))


def train(method, plan, resume=None):
    ckpt, log = path(method)
    pins = lock(plan)
    state = LOCAL / (method + "-optimizer.pt")
    if ckpt.exists() or log.exists():
        raise FileExistsError(log)
    if state.exists() != (resume is not None) or (resume and sha(state) != resume):
        raise ValueError("Explicit trusted resume pin required")
    with job(fraction=0.73) as run:
        if run.world != 1:
            raise ValueError("A single card owns each training run")
        t = time.perf_counter()
        cv2.setNumThreads(1)
        torch.manual_seed(SEED)
        d = run.device
        torch.backends.cudnn.allow_tf32 = True
        dset = Data(d)
        net = Brush(dset.classes).to(d, memory_format=torch.channels_last)
        count = sum(p.numel() for p in net.parameters())
        opt = torch.optim.AdamW(
            net.parameters(), lr=rate(1), betas=(0.9, 0.96), fused=True, weight_decay=0.025
        )
        initial = sha256(
            b"".join(v.detach().cpu().numpy().tobytes() for v in net.state_dict().values())
        ).hexdigest()
        logs = []
        elapsed = 0
        last = 0
        if resume:
            old = torch.load(state, map_location="cpu", weights_only=True)
            if (old["method"], old["order"], old["initial"], old["pins"]) != (
                method,
                dset.digest,
                initial,
                pins,
            ):
                raise ValueError("Training state mismatch")
            last = old["n"]
            net.load_state_dict(old["net"])
            opt.load_state_dict(old["opt"])
            torch.cuda.set_rng_state(old["rng"])
            logs = old["logs"]
            elapsed = logs[-1]["wall"]
            del old
        sums = torch.zeros(4, device=d)
        ready = time.perf_counter()
        print("ready", method, dset.digest, count, last, round(ready - t, 2), flush=True)
        for i in range(last + 1, STEPS + 1):
            opt.zero_grad(set_to_none=True)
            opt.param_groups[0]["lr"] = rate(i)
            x, y, k = dset.draw(i - 1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, averages = objective(net, x, y, k, method)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 4.0)
            opt.step()
            sums[:3] += averages
            sums[3] += norm
            if not i % 512 or i in (8, 32, 128, 256):
                cls, style, acc, grad = (sums / (i - last)).tolist()
                if not math.isfinite(cls + style + acc + grad):
                    raise ArithmeticError("Nonfinite training")
                wall = time.perf_counter() - ready + elapsed
                logs.append(
                    dict(n=i, nll=cls, style=style, accuracy=acc, grad=grad, wall=wall, lr=rate(i))
                )
                print(
                    i,
                    round(cls, 4),
                    round(style, 4),
                    round(acc, 4),
                    round(grad, 3),
                    round(wall, 1),
                    round(i * TOTAL / wall),
                    flush=True,
                )
                if not i % 4096 and i < STEPS:
                    atomic_state(
                        state,
                        dict(
                            net=net.state_dict(),
                            opt=opt.state_dict(),
                            rng=torch.cuda.get_rng_state(),
                            pins=pins,
                            method=method,
                            initial=initial,
                            n=i,
                            order=dset.digest,
                            logs=logs,
                        ),
                    )
                    print("resume", i, sha(state), flush=True)
                sums.zero_()
                last = i
        torch.cuda.synchronize()
        if lock(plan) != pins or not all(
            bool(torch.isfinite(v).all()) for v in net.state_dict().values()
        ):
            raise ValueError("Invalid terminal state")
        tmp = ckpt.with_suffix(".tmp")
        save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, str(tmp))
        os.replace(tmp, ckpt)
        write(
            log,
            dict(
                method=method,
                weights=sha(ckpt),
                version=1,
                pins=pins,
                initial=initial,
                order=dset.digest,
                exposures=dset.counts,
                steps=STEPS,
                batch=TOTAL,
                named=SINGLE,
                group=GROUPS,
                seed=SEED,
                parameters=count,
                head=net.names.numel(),
                device=run.usage(),
                throughput=TOTAL * STEPS / logs[-1]["wall"],
                curve=logs,
                cpu=time.process_time(),
                wall=time.perf_counter() - t,
                setup=ready - t,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                invocation=os.environ.get("INVOCATION_ID"),
                resume=resume,
            ),
        )
        print("sealed", method, sha(log), sha(ckpt))


if __name__ == "__main__":
    train(*sys.argv[1:])
