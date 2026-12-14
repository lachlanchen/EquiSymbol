"""Train a common density/phase sensor on named pages with the names removed."""

from __future__ import annotations
import math
from pathlib import Path
import sys
import time

import numpy as np
from safetensors.torch import save_file, load_file
import torch
import torch.nn.functional as F

from radial.stream_column_phase import H, Phase, observed, SCALE
from research import column_phase_sources as data
from research.stream_runtime import job
from research.stream_type import Typesetter
from research.stream_legend import H as TILE, sha, read, write

PIN = "531887307ba31bdd77420d0a404a8c3b189208e040fe21f47fbbeeef2cbde3ff"
P = data.PUBLIC
L = data.LOCAL
STATE = L / "phase.safetensors"
PACK = L / "columns.f32"
FIT = P / "fit.json"
ARCH = P / "network.md"
SEED = 782162
N = 16384
B = (64, 48, 48)
W = 512
INPUT = 640
CAP = 64
K = 12


def bindings():
    data.check(sha(data.PREP) == PIN, "page set")
    src = read(data.PREP)
    data.check(all(sha(f) == t for f, t in src["projection"].items()), "source drift")
    return {
        str(p): sha(p)
        for p in (
            ARCH,
            data.PREP,
            "research/stream_type.py",
            "research/stream_runtime.py",
            "research/fit_column_phase.py",
            "radial/stream_column_phase.py",
            "tests/test_column_phase.py",
        )
    }


def labels(bounds, x, step):
    """Integral of constant density on each interval. No density in the gaps."""
    left, right = bounds.unbind(-1)
    u = torch.cat((x - step / 2, x, x + step / 2), dim=1)
    # Bounds are sorted. Sentinels are far outside all augmented crops.
    i = torch.searchsorted(right.contiguous(), u, right=True).clamp_max(bounds.shape[1] - 1)
    a = left.gather(1, i)
    b = right.gather(1, i)
    v = ((u - a) / (b - a).clamp(min=0.01)).clamp(0, 1)
    lo, _, hi = (v + i).chunk(3, dim=1)
    mid = v.chunk(3, dim=1)[1]
    phase = math.tau * mid
    return phase.cos(), phase.sin(), hi - lo, ((mid > 0) & (mid < 1)).float()


def loss_parts(raw, truth):
    u, v, d, m = truth
    a, b, r, _ = observed(raw)
    gap = r - d
    local = (a - u).square() + (b - v).square()

    def mass(n):
        return F.avg_pool1d(gap.unsqueeze(1), n, stride=4).square().mean()

    return torch.stack(
        [
            local.mean(),
            (SCALE * gap).square().mean(),
            100 * mass(16),
            512 * mass(64),
            F.binary_cross_entropy_with_logits(raw[:, 3], m),
        ]
    )


def rate(step):
    a = min(step / 384, 1.0)
    b = (1 + math.cos(math.pi * max(0, step - 384) / (N - 384))) / 2
    return a * (0.00006 + 0.00244 * b)


def pad(boxes):
    n = CAP - boxes.shape[1]
    return F.pad(boxes, (0, 0, 0, n), value=65536.0)


class Sources:
    def __init__(self, device, n=B):
        self.alloc = n
        self.press = Typesetter(device)
        self.device = device
        stamp = read(data.PREP)["bank"]
        data.check(sha(L / stamp["file"]) == stamp["sha256"], "private rectangles changed")

        def send(x):
            return torch.from_numpy(x).to(device)

        with np.load(L / stamp["file"], allow_pickle=False) as z:
            w = z["widths"].astype(np.int64)
            self.w = send(w)
            self.start = send(w.cumsum() - w)
            self.paper = send(z["pixels"])
            k = z["lengths"].astype(np.int64)
            data.check(
                k.max() < CAP
                and w.max() < INPUT
                and sum(k) == len(z["boxes"])
                and w.sum() == len(z["pixels"]) == stamp["columns"],
                "bank size",
            )
            fill = np.full((len(w), CAP, 2), 65536.0, dtype="<f4")
            fill[np.arange(CAP) < k[:, None]] = z["boxes"]
            self.boxes = send(fill)
            self.ids = [send(np.flatnonzero(z["vertical"] == i)) for i in range(2)]

    def pick(self, n, a=0.0, b=1.0, k=1):
        return torch.rand((n, k), device=self.device) * (b - a) + a

    def real(self):
        n, m, _ = self.alloc
        ids = torch.cat(
            [
                pool[torch.randint(len(pool), (k,), device=self.device)]
                for k, pool in zip((n, m), self.ids)
            ]
        )
        w = self.w[ids, None]
        i = torch.arange(INPUT, device=self.device)[None, :]
        ink = (
            1.0
            - self.paper[self.start[ids, None] + torch.minimum(i, w - 1)].float().transpose(1, 2) / 255.0
        )
        # Whiten the paper using the modal range of each print line. A colour
        # profile must not give the model the ID of a printing.
        inside = (i < w)[:, None]
        ink = ink * inside
        background = ink.amin(1).sum(1, keepdim=True) / w.float()
        high = ink.amax((1, 2))[:, None]
        ink = ((ink - background[:, :, None]) / (high - background).clamp(min=0.15)[:, :, None]).clamp(
            0, 1
        )
        return ink, self.boxes[ids], w.float(), ids

    def set_type(self):
        n = self.alloc[2]
        code, length, font = self.press.sample(n, K)
        width = self.press.widths[font, code]
        tile = self.press.entries[font, code]
        t = torch.arange(K, device=self.device)
        ok = t[None] < length[:, None]
        vert = (self.pick(n) < 0.52) & (code.ge(768) & ok).any(1, keepdim=True)
        track = self.pick(n, -1.0, 3.0) + self.pick(n, -0.65, 0.65, K)
        adv = (width + track).round().clamp(6, TILE)
        adv = torch.where(vert, torch.full_like(adv, TILE), adv)
        end = adv.cumsum(1)
        extent = (adv * ok).sum(1, keepdim=True)
        front = end - adv
        rect = torch.stack((front, end), -1)
        rect = pad(rect.masked_fill(~ok[..., None], 65536.0))
        x = torch.arange(TILE, device=self.device)
        src = self.press.atlas[tile.long()[:, :, None] * TILE + x[None, None, :]]
        # The atlas is column-major. Center the glyph across a vertical column.
        col = x[None, None, :] - torch.div(TILE - width[:, :, None], 2, rounding_mode="floor")
        moved = src.gather(2, col.long().clamp(0, TILE - 1)[..., None].expand(-1, -1, -1, TILE))
        moved = moved * ((col >= 0) & (col < width[:, :, None]))[..., None]
        src = torch.where(vert[:, :, None, None], moved.transpose(-1, -2), src)
        x = torch.arange(INPUT, device=self.device)[None, :].expand(n, -1)
        owner = torch.searchsorted(end, x.contiguous().float(), right=True).clamp_max(K - 1)
        dx = x - front.gather(1, owner).long()
        use = (x < extent) & (vert | (dx < width.gather(1, owner)))
        at = owner * TILE + dx.clamp(0, TILE - 1)
        row = src.reshape(n, K * TILE, TILE).gather(1, at[..., None].expand(-1, -1, TILE))
        row = row.transpose(1, 2).float() / 255.0 * use[:, None]
        return (
            F.interpolate(
                row.unsqueeze(1), size=(H, INPUT), mode="bilinear", align_corners=False
            ).squeeze(1),
            rect,
            extent,
            code,
        )

    @torch.no_grad()
    def draw(self):
        n = sum(self.alloc)
        plane, rect, width, order = self.real()
        extra, cells, extent, labels_used = self.set_type()
        plane = torch.cat((plane, extra), 0).float()
        rect = torch.cat((rect, cells), 0).float()
        width = torch.cat((width, extent), 0)

        def u(a, b):
            return self.pick(n, a, b)

        stretch = u(0.82, 1.30)
        sx = stretch * u(0.91, 1.08)
        sy = stretch * u(0.89, 1.09)
        remaining = W - width * sx
        room = remaining.clamp(0, 24)
        shift = torch.where(u(0, 1) < 0.54, room, remaining) * u(0, 1)
        bias = torch.arange(W, device=self.device).float()[None] + 0.5
        x = (bias - shift) / sx
        y = torch.arange(H, device=self.device).float()[None, :, None] + 0.5 - H / 2
        gx = (x[:, None] + y * u(-0.06, 0.06)[:, :, None]) * 2 / INPUT - 1
        gy = (
            (
                y / sy[:, :, None]
                + u(-2.0, 2.0)[:, :, None]
                + (bias[:, None] - W / 2) * u(-0.008, 0.008)[:, :, None]
            )
            * 2
            / H
        )
        rgb = F.grid_sample(plane[:, None], torch.stack((gx, gy), -1), align_corners=False)
        imp = F.avg_pool2d(rgb, 3, 1, 1)
        amp = u(-0.45, 0.52)[:, :, None, None]
        rgb = rgb + (imp - rgb) * amp
        mx = F.max_pool2d(rgb, 3, 1, 1)
        mx = rgb + (mx - rgb) * u(-0.26, 0.32)[:, :, None, None]
        reduced = F.interpolate(
            F.avg_pool2d(mx, 2), scale_factor=2, mode="bilinear", align_corners=False
        )
        band = mx + (reduced - mx) * u(-1.8, 0.91).clamp(min=0)[:, :, None, None]
        xray = band[:, 0] * u(0.78, 1.35)[:, :, None] + u(-0.075, 0.12)[:, :, None]
        xray += torch.randn_like(xray) * u(0, 0.055)[:, :, None]
        truth = labels(rect, x, 1 / sx)
        return xray.clamp_(0, 1), truth, order, labels_used


def train(device):
    torch.manual_seed(SEED)
    src = Sources(device)
    model = Phase().to(device=device, memory_format=torch.channels_last)
    params = list(model.parameters())
    npars = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=rate(1), betas=(0.9, 0.99), weight_decay=0.01, fused=True)
    totals = torch.zeros(7, device=device)
    prev = 0
    history = []
    visits = torch.empty((N, sum(B[:2])), dtype=torch.int32, device=device)
    deck = torch.empty((N, B[2], K), dtype=torch.int32, device=device)
    clock = time.perf_counter()
    coeff = torch.tensor([1.0, 0.37, 0.2, 0.13, 0.065], device=device)
    for t in range(1, N + 1):
        opt.param_groups[0]["lr"] = rate(t)
        image, truth, visits[t - 1], deck[t - 1] = src.draw()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = model(image)
        parts = loss_parts(raw, truth)
        loss = parts @ coeff
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
        opt.step()
        totals += torch.cat((parts.detach(), loss.detach()[None], norm.detach()[None]))
        if t in (1, 4, 32, 128) or t % 256 == 0:
            if not totals.isfinite().all():
                raise ArithmeticError("loss or gradient failed")
            row = dict(
                step=t,
                mean=(totals / (t - prev)).tolist(),
                steps=t - prev,
                seconds=time.perf_counter() - clock,
                peak=torch.cuda.max_memory_allocated(),
            )
            history.append(row)
            print(
                t, *(f"{z:.5f}" for z in row["mean"]), round(row["seconds"], 2), row["peak"], flush=True
            )
            totals.zero_()
            prev = t
    elapsed = time.perf_counter() - clock
    model.eval().requires_grad_(False)
    save_file({k: v.cpu().contiguous() for k, v in model.state_dict().items()}, str(STATE))
    cpu = Phase().eval()
    cpu.load_state_dict(load_file(STATE))
    packed = cpu.filters()
    data.check(npars < 42000 and packed.size <= npars, "shape limit")
    packed.tofile(PACK)
    people = visits.cpu().numpy()
    counts = np.bincount(people.ravel(), minlength=len(src.w))
    return dict(
        seed=SEED,
        updates=N,
        train_seconds=elapsed,
        observations=N * sum(B),
        mixture=list(B),
        sampled_columns=N * sum(B) * W,
        parameters=npars,
        packed_coefficients=int(packed.size),
        seen_lines=int((counts > 0).sum()),
        visits=[int(counts.min()), int(counts.max())],
        epoch_order=data.digest(people.tobytes()),
        additional=data.digest(deck.cpu().numpy().tobytes()),
        state=sha(STATE),
        state_bytes=STATE.stat().st_size,
        deploy=sha(PACK),
        deploy_bytes=PACK.stat().st_size,
        history=history,
    )


def run(plan):
    start = time.perf_counter()
    if not __debug__ or plan != sha(ARCH):
        raise ValueError("unsigned schedule")
    if any(x.exists() for x in (STATE, PACK, FIT)):
        raise FileExistsError("refusing to replace model")
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].strip(
        "/"
    )
    quota, period = map(int, (group / "cpu.max").read_text().split())

    def measure(s):
        return int((group / s).read_text())

    if measure("memory.max") > 12 * 2**30 or measure("memory.swap.max") != 0 or quota > 2 * period:
        raise RuntimeError("host bounds")
    b = bindings()
    torch.set_num_threads(1)
    with job(fraction=0.48) as owner:
        if owner.world != 1 or "4090" not in torch.cuda.get_device_name():
            raise RuntimeError("one 4090 required")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        result = train(owner.device)
        data.check(torch.cuda.max_memory_reserved() < 15 * 2**30, "over budget")
        info = owner.usage()
    data.check(b == bindings(), "code changed during fit")
    write(
        FIT,
        dict(
            result,
            bindings=b,
            usage=info,
            wall_s=time.perf_counter() - start,
            cgroup=dict(
                peak=measure("memory.peak"),
                cpu=(group / "cpu.stat").read_text().splitlines(),
                swap=measure("memory.swap.peak"),
            ),
        ),
    )
    print(sha(FIT), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
