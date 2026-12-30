"""Continue a compact bilingual eye. Predict ink features at matching positions across styles."""

import math

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load

from equisymbol import line_encoder as enc
from research.paired_type import learning as f, loss, study as old

from . import ink, study as s
from .study import c

B = f.BATCH
PERIOD = f.m.N // (B // 2)
TOTAL = s.EPOCHS * PERIOD
GROUP = 48


def bindings(pin):
    return [
        *f.files(s.MATERIAL),
        s.R / "learn.py",
        s.R / "ink.py",
        "tests/test_writing_hands.py",
        c.check(s.path("ink"), pin),
        c.check(old.path("pair"), s.STOCK),
    ]


def rate(i):
    if i < 1 or i > TOTAL:
        raise ValueError(i)
    if i <= 768:
        return 4e-4 * i / 768
    return 2e-5 + 1.9e-4 * (1 + math.cos(math.pi * (i - 768) / (TOTAL - 768)))


def order():
    rng = np.random.default_rng(s.SEED)
    n = f.m.N
    size = TOTAL

    def draw(width):
        return np.stack([rng.permutation(n) for _ in range(size * width // n)]).reshape(
            size, width
        )

    table = np.concatenate([draw(24), n + draw(24), n + draw(48)], axis=1).astype("<i4")
    for part in (table[:, :24], table[:, 24:48] - n, table[:, 48:] - n):
        for run in part.reshape(-1, n):
            assert np.array_equal(np.sort(run), np.arange(n))
    return table, c.digest(table.tobytes())


def compose(plain, other, atlas, step):
    """Apply the same continuous geometry to both renderings, preserving their horizontal alignment."""
    n, count = plain.shape
    assert count == f.m.LENGTH and other.shape == plain.shape
    dev = plain.device
    size = ink.SIDE
    width = size * count
    tiles = atlas[torch.stack([plain, other], dim=1)]
    u = tiles.transpose(-3, -2).reshape(n, 2, size, width).float()
    rng = torch.Generator(device=dev).manual_seed(s.SEED + int(step) * 37)
    h, w, skew, shift, gain, dilate, tone = torch.rand(
        7, n, 1, 1, generator=rng, device=dev
    ).unbind()
    h = 20 + 10 * h
    w = (count * h * (0.82 + 0.29 * w)).clamp(410, 746)
    y = (
        2
        * (
            (torch.arange(32, device=dev).float() + 0.5)[None, :, None]
            - 16.0
            + (shift - 0.5) * 2.4
        )
        / h
    )
    x = (
        2
        * (
            (torch.arange(768, device=dev).float() + 0.5)[None, None, :]
            - 8.0
            + 4.0 * (skew - 0.5) * y
        )
        / w
        - 1.0
    )
    positions = torch.stack((x, y.expand_as(x)), dim=-1)
    top = F.max_pool2d(u, 3, stride=1, padding=1)
    base = -F.max_pool2d(-u, 3, stride=1, padding=1)
    alpha = (dilate * 1.20 - 0.5)[:, None]
    u = u + alpha * (torch.where(alpha > 0, top, u) - torch.where(alpha > 0, u, base))
    out = F.grid_sample(u, positions, align_corners=False)
    blurred = F.avg_pool2d(out, 3, stride=1, padding=1)
    out = (
        (
            (out + (blurred - out) * (0.5 * tone[:, None].square()))
            * (0.80 + 0.49 * gain[:, None])
        )
        .round()
        .clamp_(0, 255)
        .byte()
    )
    # Only score hidden representations overlapping the line, and ensure every row has a target.
    frames = torch.arange(768 // f.m.a.STRIDE, device=dev)[None, :]
    inside = (frames >= 2) & (frames < ((8 + w[:, 0]) / f.m.a.STRIDE))
    hide = enc.positions(inside[:, :, None], step, rng) & inside
    ensure = inside & ((frames - (4 + step % 85)).abs() < 6)
    hide = torch.where(hide.any(1, keepdim=True), hide, ensure)
    return out[:, 0].contiguous(), out[:, 1].contiguous(), hide


class Course:
    def __init__(self, pin):
        raw = s.read("ink", pin)
        self.data = old.read("material", s.MATERIAL)
        self.x, self.y = f.arrays(self.data)
        self.order, self.trace = order()
        self.sequence = torch.from_numpy(self.order).long().cuda()
        n = f.m.N
        codes = self.y[n : 2 * n, 1:25]
        assert c.digest(codes.astype("<u2").tobytes()) == raw["labels"]
        self.plain = torch.as_tensor(codes, dtype=torch.int64, device="cuda")
        self.styled = torch.as_tensor(
            np.fromfile(s.file(raw, ink.TRAIN), "<i4"), device="cuda"
        ).view(s.EPOCHS, n, -1)
        self.atlas = torch.as_tensor(
            np.fromfile(s.file(raw, ink.ATLAS), "u1"), device="cuda"
        ).view(raw["forms"], ink.SIDE, ink.SIDE)
        assert self.styled.shape[-1] == 24

    def batch(self, i):
        j = i - 1
        ids = self.sequence[j]
        replay = self.x[ids[:48]]
        line = ids[48:] - f.m.N
        plain, other, mask = compose(
            self.plain[line], self.styled[j // PERIOD, line], self.atlas, i
        )
        return replay, plain, other, mask, self.y[self.order[j]]


def restore():
    report = old.read("pair", s.STOCK)
    net = f.p.Eye("pair")
    net.load_state_dict(
        load(old.file(report, "pair.safetensors").read_bytes()), strict=True
    )
    assert (
        f.old.code(net) == report["state"] and f.parameters(net) == report["parameters"]
    )
    return net.to(device="cuda", memory_format=torch.channels_last)


class Learn:
    def __init__(self, arm):
        assert arm in s.ARMS
        f.initialize()
        self.net = restore().train()
        self.initial = f.old.code(self.net)
        self.params = list(self.net.parameters())
        if arm == "predict":
            self.teacher = restore().eval().requires_grad_(False)
            self.predictor = enc.Predictor().cuda()
            self.params += list(self.predictor.parameters())
        self.temporary = (
            sum(p.numel() for p in self.params) - f.parameters(self.net)["camera"]
        )
        self.opt = torch.optim.AdamW(
            self.params, lr=rate(1), weight_decay=0.01, fused=True
        )
        self.arm = arm

    def step(self, i, batch):
        replay, plain, other, mask, y = batch
        self.opt.zero_grad(set_to_none=True)
        self.opt.param_groups[0]["lr"] = rate(i)
        labels = loss.encode(y, replay.device)
        combined = torch.cat([replay, plain if self.arm == "print" else other], dim=0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.net.scan(combined)
            h = self.net.context(z)
            root = f.p.normalized(self.net.score(h))
            read = loss.objective(root, h, self.net.refine, labels)
            if self.arm == "predict":
                future = self.predictor(self.net, self.teacher, plain, z[48:], mask)
            else:
                future = read.new_zeros(())
            value = read + 0.5 * future
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.params, 2.0, foreach=True)
        info = torch.stack([read.detach(), future.detach(), norm]).cpu().tolist()
        if not np.isfinite(info).all():
            raise FloatingPointError((i, info))
        self.opt.step()
        return info
