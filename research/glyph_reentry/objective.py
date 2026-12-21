"""Warp both the local field and its target. Positives share a complete spelling."""

import torch
import torch.nn.functional as F
from equisymbol.visual_dialogue import word_vision as m


def illumination(x, inv=0.22):
    b = x.size(0)

    def unit():
        return torch.rand((b, 1, 1, 1), device=x.device)

    gain = (0.63 + unit() * 0.78) * torch.where(unit() < inv, -1.0, 1.0)
    z = (x - 127.5) * gain + 127.5 + 70 * (unit() - 0.5)
    return (z + torch.randn_like(z) * (unit() * 8)).clamp(0, 255)


def field(x, labels):
    # Forward map from source pixel boundary coordinates to destination.
    b, _, h, w = x.shape
    assert h == w
    device = x.device
    a = torch.rand((b, 1, 4), device=device)
    zoom = 0.72 + 0.66 * a[:, :, :1]
    disp = (a[:, :, 1:3] - 0.5) * w * 0.24
    reflect = a[:, :, 3:4] < 0.5
    signs = torch.cat((1 - 2 * reflect.float(), torch.ones_like(zoom)), -1)
    scale = signs * zoom
    center = (labels[:, :, :2] - w / 2) * scale + disp + w / 2
    span = labels[:, :, 2:] * zoom
    axes = torch.arange(w, device=device, dtype=torch.float32) + 0.5 - w / 2
    u, v = torch.meshgrid(axes, axes, indexing="xy")
    plane = torch.stack((u, v), -1).view(1, -1, 2)
    grid = ((plane - disp) * (2.0 / w) / scale).reshape(b, h, w, 2)
    photo = F.grid_sample(x.float() - 127.5, grid, align_corners=False) + 127.5
    return illumination(photo), torch.cat((center, span), -1)


def site_targets(labels, height, width):
    # Soft suppression of negatives around every centre. Keep all coincident
    # regression targets, and only one heatmap target at their common position.
    n = labels.size(0)
    loc, span = (labels / m.STRIDE).split(2, -1)
    x, y = loc.unbind(-1)
    ok = (
        (x >= 0)
        & (y >= 0)
        & (x < width)
        & (y < height)
        & (span[..., 0] > 0)
        & (span[..., 1] > 0)
    )
    rounded = loc.floor()
    off = loc - rounded
    axis = torch.arange(-3, 4, device=loc.device)
    a, b = torch.meshgrid(axis, axis, indexing="xy")
    delta = torch.stack((a, b), -1).reshape(1, 1, -1, 2)
    cx, cy = (rounded.long().unsqueeze(2) + delta).unbind(-1)
    valid = ok.unsqueeze(-1) & (cx >= 0) & (cx < width) & (cy >= 0) & (cy < height)
    sigma = (span * 0.145).clamp(0.52, 1.9)
    heat = torch.exp(-0.5 * (delta / sigma.unsqueeze(2)).square().sum(-1)) * valid
    addr = (cy * width + cx).clamp(0, height * width - 1)
    map = torch.zeros((n, width * height), device=labels.device)
    map.scatter_reduce_(1, addr.flatten(1), heat.flatten(1), reduce="amax")
    return map, addr[:, :, 24], off, span, ok


def rectangular_iou(cx, wh, qx, qh):
    upper = torch.minimum(cx + 0.5 * wh, qx + 0.5 * qh)
    lower = torch.maximum(cx - 0.5 * wh, qx - 0.5 * qh)
    inter = (upper - lower).clamp_min(0).prod(-1)
    return inter / (wh.prod(-1) + qh.prod(-1) - inter).clamp_min(1.0e-8)


def localization(out, labels):
    batch, h, w, _ = out.shape
    heat, ix, off, span, mask = site_targets(labels, h, w)
    view = out.reshape(batch, h * w, 5)
    score = view[:, :, 0]
    p = score.sigmoid()
    positive = heat == 1
    n = positive.sum().clamp_min(1)
    site = (
        torch.where(
            positive,
            (1 - p).square() * F.softplus(-score),
            p.square() * (1 - heat).pow(4) * F.softplus(score),
        ).sum()
        / n
    )
    z = view[:, :, 1:].gather(1, ix[..., None].expand(-1, -1, 4))
    xy, s = m.center(z)
    overlap = rectangular_iou(xy, s, off, span)
    size = F.smooth_l1_loss(
        s.log(), span.clamp_min(0.025).log(), beta=0.2, reduction="none"
    ).sum(-1)
    near = (xy - off).abs().sum(-1)

    def mean(v):
        return (v * mask).sum() / mask.sum().clamp_min(1)

    cost = site + mean(2.0 * (1.0 - overlap) + 0.5 * size + 0.6 * near)
    return cost, torch.stack(
        [
            site.detach(),
            mean(overlap.detach()),
            mean((overlap.detach() >= 0.5).float()),
            mean(p.detach().gather(1, ix)),
        ]
    )


def detect(net, items, ids):
    pages, labels = items
    x, t = field(pages.index_select(0, ids), labels.index_select(0, ids))
    return localization(net(x), t)


def jitter(x, amount):
    # Grid spans the same rectangle at neutral parameters. Out-of-image
    # context inherits the nearest edge without inserting a black frame.
    b, _, h, w = x.shape
    r = (torch.rand((b, 1, 1, 6), device=x.device) - 0.5) * (2 * amount)
    a, bias, slant, d, offset, t = r.unbind(-1)
    u, v = torch.meshgrid(
        (torch.arange(w, device=x.device) + 0.5) * (2.0 / w) - 1,
        (torch.arange(h, device=x.device) + 0.5) * (2.0 / h) - 1,
        indexing="xy",
    )
    grid = torch.stack(
        (
            u * (1 + a * 0.12) + 0.08 * bias + 0.035 * slant * v,
            v * (1 + d * 0.19) + 0.12 * offset + 0.23 * t * u,
        ),
        -1,
    )
    z = F.grid_sample(
        x.float(), grid, mode="bilinear", padding_mode="border", align_corners=False
    )
    return illumination(z, inv=0.3)


def align(a, b, classes):
    # Stay in FP32. All views carrying a given spelling are positive.
    with torch.autocast(device_type=a.device.type, enabled=False):
        v = 24.0 * (a.float() @ b.float().T)
        same = classes[:, None] == classes[None, :]
        both = v.masked_fill(~same, -torch.inf)
        nats = sum((v.logsumexp(k) - both.logsumexp(k)).mean() for k in (0, 1)) * 0.5
        hits = (classes.index_select(0, v.detach().argmax(0)) == classes).float().mean()
    return nats, hits


def match(net, items, ids):
    photos, queries, index, targets = items
    sel = index.index_select(0, ids)
    t = torch.randint(1, 4, (len(ids), 1), device=ids.device)
    query = queries.index_select(0, sel.gather(1, t).squeeze(1))
    x = torch.cat((jitter(photos.index_select(0, ids), 1.0), jitter(query, 0.72)))
    code, slots = net(x, aux=True)
    cls = sel[:, 0]
    a, b = code.chunk(2)
    nats, hits = align(a, b, cls)
    goals = targets.index_select(0, cls).repeat(2, 1)
    d = F.cross_entropy(slots.flatten(0, 1), goals.flatten())
    correct = (slots.detach().argmax(-1) == goals).sum() / (goals >= 0).sum()
    return nats + 0.5 * d, torch.stack((nats.detach(), hits, d.detach(), correct))
