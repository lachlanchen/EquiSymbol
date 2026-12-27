"""Learn a two-dimensional camera on noisy training page annotations."""

from pathlib import Path
import sys
import numpy as np
from safetensors.torch import save, load_file
import torch
import torch.nn.functional as F
from torch import nn
from equisymbol.document_eye import retina as r
from equisymbol.ink_span import eye
from research.ink_span import optics, scan
from . import atlas as a, study as z
from .study import c, s

PLAN = {"centres": (12288, 48, 0.002), "fovea": (16384, 768, 0.0015)}
METRICS = {
    "centres": (
        "loss",
        "map",
        "shift",
        "extent",
        "centre_recall_at_034",
        "centres",
        "norm",
    ),
    "fovea": ("loss", "photo", "print", "right_photo", "right_print", "norm"),
}


def jitter(gray, hard):
    b = len(gray)

    def uniform():
        return torch.rand((b, 1, 1), device=gray.device)

    reversal = uniform() < 0.12
    delta = 0.5 * uniform() - 0.25 if hard else 0.2 * uniform() - 0.10
    factor = 0.7 + uniform() * 0.7 if hard else 0.8 + uniform() * 0.45
    x = (gray.float() / 255 - 0.5) * factor + delta + 0.5
    if hard:
        x = x + 0.04 * uniform() * torch.randn_like(x)
    return 255 * torch.where(reversal, 1 - x, x).clamp(0, 1)


def targets(b, ny, nx):
    """Use nearest centre and the earliest original annotation on ties."""
    batch, slots, _ = b.shape
    xy = b[:, :, :2] / r.STRIDE
    xy_bin = xy.floor().long()
    frac = xy - xy_bin - 0.5
    active = b[:, :, 2] > 0
    idx = xy_bin[:, :, 1] * nx + xy_bin[:, :, 0]
    left = ny * nx
    idx = idx.masked_fill(~active, left)
    dst = b.new_full((batch, left + 1), torch.inf)
    delta = (frac**2).sum(-1)
    dst.scatter_reduce_(1, idx, delta, reduce="amin")
    best = (dst.gather(1, idx) == delta) & active
    positions = torch.arange(slots, device=b.device)[None, :].expand_as(idx)
    closest = torch.full_like(dst, slots, dtype=torch.long)
    closest.scatter_reduce_(1, idx, positions.masked_fill(~best, slots), reduce="amin")
    occupied = (closest[:, :-1] < slots).reshape(batch, ny, nx)
    take = (positions == closest.gather(1, idx)) & best
    shapes = (b[:, :, 2:4].clamp_min(2.0) / 16).log()
    return occupied, take, idx.masked_fill(~active, 0), frac, shapes


def centre_loss(logits, b):
    n, h, w, _ = logits.shape
    z = logits[..., 0]
    mask, valid, idx, delta, wh = targets(b, h, w)
    count = valid.float().sum().clamp_min(1)
    p = z.sigmoid()
    nearby = mask.float()[:, None]
    outer = F.max_pool2d(nearby, 5, stride=1, padding=2)[:, 0]
    inner = F.max_pool2d(nearby, 3, stride=1, padding=1)[:, 0]
    factor = (1 - 0.17 * outer - 0.37 * inner) ** 4
    loss = (
        torch.where(
            mask, F.softplus(-z) * (1 - p).square(), factor * F.softplus(z) * p.square()
        ).sum()
        / count
    )
    site = logits.reshape(n, h * w, 5).gather(1, idx[:, :, None].expand(-1, -1, 5))
    regression = site[..., 1:]
    shift = F.smooth_l1_loss(regression[:, :, :2], delta, reduction="none", beta=0.15)
    sizes = F.smooth_l1_loss(regression[:, :, 2:], wh, reduction="none", beta=0.10)
    a1 = (shift.sum(-1) * valid).sum() / count
    a2 = (sizes.sum(-1) * valid).sum() / count
    total = loss + 1.5 * a1 + 0.8 * a2
    hits = ((p >= 0.34) & mask).sum() / count
    return total, torch.stack((total, loss, a1, a2, hits, count)).detach()


def real_indices(labels):
    x, y, w, h, v = labels.unbind(-1)
    return (
        (
            (v >= 0)
            & (x > 12)
            & (y > 12)
            & (x < a.WIDTH - 12)
            & (y < a.HEIGHT - 12)
            & (w >= 0.36 * h)
            & (w < 2 * h)
            & (h >= 9)
            & (h <= 64)
            & (w >= 5)
        )
        .flatten()
        .nonzero()
        .flatten()
    )


def photo(gray, b, j, amount):
    idx = j[torch.randint(len(j), (amount,), device=j.device)]
    values = b.reshape(-1, 5)[idx]
    return r.sample(gray, values[:, :4], idx // b.size(1), True), values[:, 4].long()


def art(bank, n):
    dev = bank.tiles.device
    target = optics.identities(bank, (n,))
    face = torch.randint(4, (n,), device=dev)
    values = 255 - bank.tiles[face, target]
    width = bank.widths[face, target].float()
    box = torch.stack((width * 0.5, width * 0 + 16, width, width * 0 + 28), dim=1)
    return r.sample(values, box, torch.arange(n, device=dev), True), target


def class_loss(scores, targets, n):
    loss = F.cross_entropy(scores, targets, reduction="none")
    correct = (scores.argmax(-1) == targets).float()
    return loss.mean(), torch.stack(
        (
            loss.mean(),
            loss[:n].mean(),
            loss[n:].mean(),
            correct[:n].mean(),
            correct[n:].mean(),
        )
    ).detach()


def camera(key):
    if key == "centres":
        return r.Centres()
    assert key == "fovea"
    base = nn.ModuleDict(dict(eye=eye.Eye(a.SIZE), regions=eye.Regions()))
    base.load_state_dict(load_file(a.optical()))
    model = r.Fovea(base.eye.basis)
    model.inherit(base.eye)
    return model


def weights(key):
    return z.W / (key + ".safetensors")


def restore(key, record, device):
    model = camera(key)
    model.load_state_dict(
        load_file(c.check(weights(key), record["state"])), strict=True
    )
    model.to(device)
    model.requires_grad_(False)
    model.eval()
    return model


def main(key, pin):
    steps, batch, peak = PLAN[key]
    more = [a.g.receipt("fit"), s.ALPHABET, a.optical()] if key == "fovea" else []
    t, bound = a.start(
        key,
        z.path("patches"),
        z.R / "fit.py",
        z.S / "retina.py",
        s.R / "scan.py",
        s.R / "optics.py",
        Path("research/train_stream_corpus.py"),
        Path("research/named_drawings/study.py"),
        *more,
        gpu=True,
    )
    rec = z.read("patches", pin)
    devices = s.energy()
    torch.manual_seed(z.SEED + int(key == "fovea"))
    model = camera(key).cuda()
    if key == "centres":
        model.to(memory_format=torch.channels_last)
    else:
        model.trunk.to(memory_format=torch.channels_last)
    gray = torch.from_numpy(
        a.as_map(rec, a.PATCHES, np.uint8, (-1, a.HEIGHT, a.WIDTH))
    ).cuda()
    boxes = torch.from_numpy(a.as_map(rec, a.LABELS, "<f4", (-1, a.SLOTS, 5))).cuda()
    assert len(gray) == len(boxes) == a.MAX_PATCHES
    photos = 0
    samples = 0
    if key == "fovea":
        load = optics.Bank.load(a.load(), "cuda")
        accepted = real_indices(boxes)
        samples = len(accepted)
        assert samples > 10000
        photos = batch * 3 // 4
    checks = []

    def step(i):
        if key == "centres":
            picked = torch.randint(len(gray), (batch,), device="cuda")
            x = jitter(gray[picked], False)
            y = boxes[picked]
        else:
            x1, y1 = photo(gray, boxes, accepted, photos)
            x2, y2 = art(load, batch - photos)
            x = jitter(torch.cat((x1, x2), 0), True)
            y = torch.cat((y1, y2))
        if i % 512 == 0 or i + 1 == steps:
            checks.append(
                [
                    i,
                    c.digest(x.cpu().numpy().tobytes()),
                    c.digest(y.cpu().numpy().tobytes()),
                ]
            )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if key == "centres":
                return centre_loss(model(x), y)
            return class_loss(model.logits(x), y, photos)

    print("training", key, steps, batch, "available labels", samples, flush=True)
    logs = scan.run(model, step, steps, peak, 256)
    measure = s.measure(devices)
    assert all(torch.isfinite(v).all().item() for v in model.state_dict().values())
    cpu = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    h = c.install(weights(key), lambda f: f.write(save(cpu)))
    net = restore(key, dict(state=h), "cpu")
    assert all(torch.equal(v, cpu[k]) for k, v in net.state_dict().items())
    z.publish(
        key,
        t,
        bound,
        sample=pin,
        steps=steps,
        batch=batch,
        peak=peak,
        metrics=METRICS[key],
        logs=logs,
        checks=checks,
        measure=measure,
        trainable=sum(v.numel() for v in model.parameters()),
        buffers=sum(v.numel() for v in model.buffers()),
        bytes=weights(key).stat().st_size,
        photos_per_step=photos,
        sampled_from=samples,
        state=h,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
