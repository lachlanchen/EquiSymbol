"""Training-only targets. No category, box or number is read by the detector."""

from __future__ import annotations
from hashlib import sha256
import torch
import torch.nn.functional as F
import numpy as np
from equisymbol.visual_dialogue import amount_lens as m

from . import study as s
from .study import c


def data(pin, device):
    record, b = s.linked("source", pin)
    rows = list(c.consume(s.LABELS, record["training"]))
    assert len(rows) == record["overlaps"]["train"]["admitted"]
    a = np.memmap(
        c.check(s.SHAPES, record["greyscale"]),
        np.uint8,
        "c",
        shape=(len(rows), 1, *s.SHAPE),
    )
    return torch.from_numpy(a).to(device), rows, b


def index(rows, device):
    """Pad the training geometry. Only the first unambiguous occurrence is supervised."""
    n = max(len(x["candidates"]) for x in rows)
    gt = np.zeros((len(rows), n, 5), dtype=np.float32)
    identities = np.zeros((len(rows), n), dtype=np.int64)
    for i, case in enumerate(rows):
        for j, word in enumerate(case["candidates"]):
            if word["geometry"] is not None:
                gt[i, j] = word["geometry"]
        for role, t in enumerate(case["values"], 1):
            if t["status"] == "present":
                j = t["ids"][0]
                assert (
                    identities[i, j] == 0
                    and case["candidates"][j]["amount"] == t["target"]
                )
                identities[i, j] = role
    return torch.tensor(gt, device=device), torch.tensor(identities, device=device)


def fingerprint(net):
    h = sha256()
    for key, t in sorted(net.state_dict().items()):
        h.update(key.encode("utf8") + b"\0")
        h.update(t.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def lighting(x, flat=0.05):
    """Brightness, dot spread, contrast and source sensor noise."""
    b = len(x)
    d = torch.rand((b, 6, 1, 1), device=x.device)
    depth = (d[:, 0:1] - 0.25).clamp_min(0)
    blur = F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
    photo = x + depth * (blur - x)
    photo = (photo - 0.72) * (0.65 + d[:, 1:2] * 0.8) + 0.6 + 0.2 * d[:, 2:3]
    noise = torch.randn_like(photo) * (d[:, 3:4] * flat)
    return (photo + noise).clamp(0.0, 1.0)


def affine(a, g, degree=0.045):
    """Resize, translate and shear a complete training page and all its words together."""
    n = len(g)
    r = torch.rand((n, 5), device=g.device) - 0.5
    sx, sy, tx, ty, rise = (
        0.985 + 0.32 * r[:, 0],
        0.94 + 0.32 * r[:, 1],
        0.15 * r[:, 2],
        0.15 * r[:, 3],
        degree * 2 * r[:, 4],
    )
    dx, dy = m.axes(a.shape[2], a.shape[3], g.device)
    u = (dx - tx[:, None, None, None]) / sx[:, None, None, None]
    v = (dy - ty[:, None, None, None] - rise[:, None, None, None] * u) / sy[
        :, None, None, None
    ]
    grid = 2 * torch.stack((u.expand_as(v), v), -1).squeeze(1)
    z = F.grid_sample(a, grid, align_corners=False, padding_mode="border")
    cx, cy, w, h, da = g.unbind(-1)
    x = (cx - 0.5) * sx[:, None] + 0.5 + tx[:, None]
    y = (cy - 0.5) * sy[:, None] + 0.5 + ty[:, None] + rise[:, None] * (cx - 0.5)
    return z, torch.stack(
        (
            x,
            y,
            w * sx[:, None],
            h * sy[:, None],
            (da * sy[:, None] + rise[:, None]) / sx[:, None],
        ),
        -1,
    )


def supervise(field, g, category):
    """Focal centre score, subpixel location, log size, baseline and auxiliary roles."""
    b, n = g.shape[:2]
    cx, cy, w, h, a = g.unbind(-1)
    ok = (w > 0) & (h > 0) & (cx > 0) & (cx < 1) & (cy > 0) & (cy < 1)
    x = (cx * m.COLS).long().clamp(0, m.COLS - 1)
    y = (cy * m.ROWS).long().clamp(0, m.ROWS - 1)
    offsets = torch.arange(-2, 3, device=g.device)
    cols = (x[..., None, None] + offsets[None, :]).clamp(0, m.COLS - 1)
    rows = (y[..., None, None] + offsets[:, None]).clamp(0, m.ROWS - 1)
    stencil = (offsets[:, None].square() + offsets[None, :].square()).float()
    target = ok[..., None, None].float() * torch.exp(-stencil * 0.64)
    strength = field.new_zeros((b, m.ROWS * m.COLS))
    strength.scatter_reduce_(
        1, (rows * m.COLS + cols).reshape(b, -1), target.reshape(b, -1), reduce="amax"
    )
    a1 = field.flatten(1, 2)
    heat = a1[..., 0]
    p = heat.sigmoid()
    logits = torch.where(
        strength == 1,
        F.softplus(-heat) * (1 - p).square(),
        F.softplus(heat) * p.square() * (1 - strength).pow(4),
    )
    count = ok.sum().clamp_min(1)
    detection = logits.sum() / count
    active = a1.gather(1, (y * m.COLS + x)[..., None].expand(-1, -1, field.shape[-1]))
    truth = torch.stack(
        (
            cx * m.COLS - x - 0.5,
            cy * m.ROWS - y - 0.5,
            (w.clamp(0.001, 0.8) / 0.10).log(),
            (h.clamp(0.001, 0.5) / 0.025).log(),
            a * 10,
        ),
        -1,
    )
    error = F.smooth_l1_loss(active[..., 1:6], truth, beta=0.12, reduction="none")
    wts = error.new_tensor([1.0, 1.0, 1.0, 1.0, 0.43])
    location = (error * wts[None, None, :] * ok[..., None]).sum() / count
    role = F.cross_entropy(active[..., 6:].transpose(1, 2), category, reduction="none")
    factor = (1 + (category > 0).float()) * ok
    semantic = (role * factor).sum() / count
    loss = detection + 1.75 * location + 0.45 * semantic
    return loss, torch.stack([detection, location, semantic])


def overlap(a, b):
    """Pairwise axis-aligned intersection over union."""
    lo = torch.maximum(a[:, :, None, :2], b[:, None, :, :2])
    hi = torch.minimum(a[:, :, None, 2:], b[:, None, :, 2:])
    u = (a[..., 2:] - a[..., :2]).clamp_min(0).prod(-1)
    v = (b[..., 2:] - b[..., :2]).clamp_min(0).prod(-1)
    q = (hi - lo).clamp_min(0).prod(-1)
    return q / (u[:, :, None] + v[:, None, :] - q).clamp_min(1e-8)


def targets(g, cats, p):
    """Match visible candidates by largest overlap with a labelled occurrence.

    Each candidate may be assigned to only one training word. Each role keeps the
    closest assigned proposal or states that its number was not detected.
    """
    score = overlap(m.boxes(p), m.boxes(g))
    best, expected = score.max(-1)
    near = cats.gather(1, expected) * (best >= 0.26)
    allowed = (
        torch.arange(1, m.D + 1, device=p.device)[None, :, None] == near[:, None, :]
    )
    valid = best[:, None, :] * allowed
    value, ix = valid.max(-1)
    return torch.where(value > 0, ix + 1, 0), near
