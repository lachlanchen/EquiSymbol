"""Two views of a boundary. Observe a unit interval on either side of the centre."""

import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save
from equisymbol.ink_span import eye
from research.ink_span import optics as o, scan
from . import study as a
from .study import g, s, c

STEPS = 8192
LR = 5e-4


def density(b):
    idx = b["site"]
    delta = b["shift"] - 2
    other = (idx + delta.sign()).clamp(0, b["occupied"].shape[1] - 1)
    fraction = delta.abs().float() / 4
    m = torch.zeros_like(b["occupied"])
    m.scatter_add_(1, idx, 1 - fraction)
    m.scatter_add_(1, other, fraction)
    return m, other, fraction


def stretch(data, n=o.LINES, m=o.SIZE):
    dev = data.tiles.device

    def uniform(*dims):
        return torch.rand(dims, device=dev)

    def integer(cap, *dims):
        return torch.randint(cap, dims, device=dev)

    ids = o.identities(data, (n, m))
    face = integer(data.tiles.shape[0], n, 1)
    original = data.widths[face, ids]
    stride = 0.84 + 0.35 * uniform(n, 1)
    widths = (original * stride).round().long().clamp(4, 32)
    gap = integer(4, n, 1) * (uniform(n, 1) < 0.30) + integer(4, n, m) * (
        uniform(n, m) < 0.05
    )
    start = integer(23, n, 1) + (widths + gap).cumsum(1) - widths
    centers = start + widths // 2
    site = centers // 4
    occupied = torch.zeros((n, o.WIDTH // 4), device=dev)
    occupied.scatter_(1, site, 1)
    # Warp each character independently around its baseline, sharing
    # continuous line scale, contrast and vertical shift.
    source = data.tiles[face, ids].flatten(0, 1).float()
    offset = (uniform(n, 1, 1, 1) - 0.5) * 3.8
    size = 0.90 + uniform(n, 1, 1, 1) * 0.20
    axis = torch.arange(32, device=dev).float()
    x = (axis[None, None, None, :] + 0.5) * (original / widths)[:, :, None, None]
    y = (axis[None, None, :, None] - 15.5 - offset) / size + 16
    grid = (
        torch.stack([x.expand(n, m, 32, 32), y.expand(n, m, 32, 32)], dim=-1) / 16 - 1
    )
    tiles = F.grid_sample(
        source[:, None],
        grid.flatten(0, 1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    u = torch.arange(o.WIDTH, device=dev).expand(n, o.WIDTH).contiguous()
    j = torch.searchsorted(start, u, right=True).sub_(1).clamp_(0, m - 1)
    rel = u - start.gather(1, j)
    keep = (rel >= 0) & (rel < widths.gather(1, j))
    base = (torch.arange(n, device=dev)[:, None] * m + j) * 1024 + rel.clamp(0, 31)
    index = base[:, None, :] + torch.arange(32, device=dev)[None, :, None] * 32
    lines = tiles.flatten()[index] * keep[:, None]
    factor = 0.65 + 0.50 * uniform(n, 1, 1)
    low = F.avg_pool2d(lines[:, None], 3, 1, 1)[:, 0]
    blur = (uniform(n, 1, 1) < 0.42) * uniform(n, 1, 1) * 0.65
    gray = ((lines + blur * (low - lines)) * factor).round().clamp_(0, 255).byte()
    return dict(
        label=ids,
        width=widths,
        site=site,
        shift=centers % 4,
        gray=gray,
        occupied=occupied,
        last=start[:, -1] + widths[:, -1],
        valid=(site[:, 1:] > site[:, :-1]).all(1),
    )


def cost(net, b):
    z, q = net(b["gray"])
    idx = b["site"]
    m, other, fraction = density(b)
    pos = o.gather(z, idx)
    offsets = F.cross_entropy(pos[..., 1:5].flatten(0, 1), b["shift"].flatten())
    ids = torch.cat([idx, other], dim=1)
    labels = b["label"].repeat(1, 2)
    weight = torch.cat([1 - fraction, fraction], dim=1)

    def loss(logits, target):
        return (
            F.cross_entropy(
                logits.flatten(0, 1), target.flatten(), reduction="none"
            ).reshape_as(target)
            * weight
        ).sum() / idx.numel()

    widths = loss(o.gather(z[..., 5:], ids), b["width"].repeat(1, 2) - 1)
    logits = net.score(o.gather(q, ids).flatten(0, 1)).float().view(*ids.shape, -1)
    shape = loss(logits, labels)
    occ = F.binary_cross_entropy_with_logits(z[..., 0], m)
    prefix = (z[..., 0].sigmoid() - m).cumsum(1)
    diff = F.smooth_l1_loss(
        prefix, torch.zeros_like(prefix), beta=0.20, reduction="none"
    )
    total = (
        shape
        + 0.45 * offsets
        + 0.35 * widths
        + 4 * occ
        + diff.mean()
        + 0.25 * diff[:, -1].mean()
    )
    with torch.no_grad():
        tight = ((prefix.abs() < 0.5) | (m.cumsum(1).frac() != 0)).all(1)
        valid = (
            (b["last"] <= o.WIDTH)
            & b["valid"]
            & (m.amax(1) <= 1)
            & (m.sum(1) == idx.shape[1])
        ).float()
        accu = ((logits.argmax(-1) == labels) * weight).sum() / idx.numel()
        nums = torch.stack(
            [
                shape,
                occ,
                offsets,
                widths,
                diff.mean(),
                accu,
                tight.float().mean(),
                valid.mean(),
                (prefix[:, -1].abs() < 0.5).float().mean(),
            ]
        )
    return total, nums.detach()


def main(key):
    assert key in a.NEW
    t, bound = a.begin(
        key,
        a.R / "fit.py",
        s.R / "scan.py",
        s.R / "optics.py",
        g.receipt("views"),
        g.EYE,
        "research/train_stream_corpus.py",
        "research/named_drawings/study.py",
        gpu=True,
    )
    old = g.read("fit", a.GLASS)
    spec = g.read("views", old["views"])
    meta = s.load("alphabet", spec["alphabet"])
    tic = s.energy()
    torch.manual_seed(a.SEED)
    bank = o.Bank.load(meta, "cuda")
    with np.load(c.check(g.W / "views.npz", spec["state"]), allow_pickle=False) as z:
        extra = o.Bank(**{k: torch.from_numpy(z[k]).cuda() for k in z})
    assert all(
        int(d.widths.min()) >= 4 and int(d.widths.max()) <= 32 for d in (bank, extra)
    )
    model = nn.ModuleDict(dict(eye=eye.Eye(meta["n"]), regions=eye.Regions()))
    src = load_file(c.check(g.EYE, old["state"]))
    model.load_state_dict(src, strict=True)
    model.cuda().eval()
    model.eye.trunk.to(memory_format=torch.channels_last)
    model.eye.basis.requires_grad_(False)
    model.regions.requires_grad_(False)
    sites = []

    def step(i):
        batch = stretch(extra) if i % 4 else o.batch(bank)
        if i % 256 == 0 or i in (1, STEPS - 1):
            sites.append(
                {
                    k: c.digest(batch[k].cpu().numpy().tobytes())
                    for k in ("gray", "site", "shift", "label")
                }
            )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return (cost if key == "count" else o.cost)(model.eye, batch)

    logs = scan.run(model.eye, step, STEPS, LR, 256)
    assert all(x["mean"][7] == 1 for x in logs)
    state = model.cpu().eval().state_dict()
    h = c.install(
        a.camera(key),
        lambda fd: fd.write(save({k: v.contiguous() for k, v in state.items()})),
    )
    reread = load_file(c.check(a.camera(key), h))
    assert set(reread) == set(src) == set(state)
    assert all(torch.equal(state[k], reread[k]) for k in state)
    changed = [k for k in src if not torch.equal(src[k], reread[k])]
    assert changed and all(k.startswith("eye.") and k != "eye.basis" for k in changed)
    a.save(
        key,
        t,
        bound,
        state=h,
        parent=a.GLASS,
        initial=old["state"],
        parameters=old["parameters"],
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        device=s.measure(tic),
        logs=logs,
        seed=a.SEED,
        steps=STEPS,
        peak=LR,
        lines=STEPS * o.LINES,
        marks=STEPS * o.LINES * o.SIZE,
        witness=sites,
        random=c.digest(torch.cuda.get_rng_state().numpy().tobytes()),
        changed=changed,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
