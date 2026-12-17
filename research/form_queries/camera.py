"""Single-pass dense region detector. Rectangles can extend outside a training view."""

from __future__ import annotations

import torch
from torch.nn import functional as F
from equisymbol import form_queries as q

WINDOW = 512
W = WINDOW // q.GRID
BATCH = 16
STEPS = 14336
RATE = 0.002
SEED = 617341


def variation(image, small=False):
    """Photometry, independently sampled per square or strip."""
    n = len(image)
    opts = dict(device=image.device)
    a, b, c, d = torch.rand(4, n, 1, 1, 1, **opts)
    width = 3 if small else 5
    result = image * (0.68 + 0.55 * a) + 0.1 * b.square()
    degree = torch.where(c < 0.42, c * 1.5, 0.0)
    blurred = F.avg_pool2d(result, width, 1, width // 2)
    return (torch.lerp(result, blurred, degree) + torch.randn_like(image) * (0.047 * d.square())).clamp_(
        0, 1
    )


def window(page, rect, anchor):
    """An affine crop preserving at least the chosen center. Source locations in square pixels."""
    n, _, h, w = page.shape
    device = page.device
    u = torch.rand((n, 1, 5), device=device)
    size = (0.72 + 0.60 * u[:, :, 0:1]) * (0.9 + 0.2 * u[:, :, 1:3])
    boxes = rect.view(n, -1, 2, 2)
    chosen = rect.gather(1, anchor.view(n, 1, 1).expand(n, 1, 4)).view(n, 2, 2).mean(1, keepdim=True)
    origin = chosen - (16 + (WINDOW - 32) * u[:, :, 3:5]) / size
    v = torch.arange(WINDOW, device=device, dtype=torch.float32) + 0.5
    x = (origin[:, :, 0] + v / size[:, :, 0]) * (2.0 / w) - 1
    y = (origin[:, :, 1] + v / size[:, :, 1]) * (2.0 / h) - 1
    grid = torch.stack(torch.broadcast_tensors(x.unsqueeze(1), y.unsqueeze(2)), -1)
    crop = F.grid_sample(page.float() * (1 / 255.0), grid, align_corners=False)
    pos = ((boxes - origin.unsqueeze(1)) * size.unsqueeze(1)).flatten(2)
    return variation(crop), pos


def ownership(rectangles, roles, anchor):
    """Recover the representative for each occupied grid site, preferring the anchor then size."""
    n, m = roles.shape
    center = rectangles.view(n, m, 2, 2).mean(-2) / q.GRID
    visible = (roles >= 0) & (center >= 0.0).all(-1) & (center < W).all(-1)
    x, y = center.long().clamp_(0, W - 1).unbind(-1)
    index = x + W * y
    priority = torch.arange(m, device=x.device).expand_as(x) + 1
    priority = priority.scatter(1, anchor[:, None], 0).masked_fill(~visible, m + 1)
    owner = priority.new_full((n, W * W), m + 1)
    owner.scatter_reduce_(1, index, priority, "amin")
    picks = (owner.gather(1, index) == priority) & visible
    return index, picks


def vicinity(index, wh, picks):
    """Maximum elliptical positive neighborhood at each location, without a dense pair tensor."""
    sigma = torch.stack(((wh[..., 0] * 0.16).clamp(0.8, 6.0), (wh[..., 1] * 0.16).clamp(0.8, 2.5)), -1)
    x, y = index % W, index // W
    dx = torch.arange(-12, 13, device=index.device)
    dy = torch.arange(-4, 5, device=index.device)
    a = x[..., None] + dx
    b = y[..., None] + dy
    ix = (a.unsqueeze(-2) + W * b.unsqueeze(-1)).clamp(0, W * W - 1)
    weights = (dx.view(1, 1, 1, -1).float() / sigma[:, :, 0, None, None]).square()
    weights = weights + (dy.view(1, 1, -1, 1).float() / sigma[:, :, 1, None, None]).square()
    ok = (a >= 0) & (a < W)
    ok = ok.unsqueeze(-2) & ((b >= 0) & (b < W)).unsqueeze(-1) & picks[:, :, None, None]
    target = wh.new_zeros(len(index), W * W)
    target.scatter_reduce_(
        1, ix.flatten(1), torch.exp(weights * (-0.5)).masked_fill_(~ok, 0.0).flatten(1), "amax"
    )
    return target


def giou(estimate, truth):
    """Generalized overlap for corresponding boxes in the order x0,y0,x1,y1."""
    a, b = estimate.chunk(2, -1)
    c, d = truth.chunk(2, -1)
    common = (torch.minimum(b, d) - torch.maximum(a, c)).clamp_min(0).prod(-1)
    union = (b - a).prod(-1) + (d - c).prod(-1) - common
    outer = (torch.maximum(b, d) - torch.minimum(a, c)).prod(-1)
    return common / union.clamp_min(1e-5) - (outer - union) / outer.clamp_min(1e-5)


def loss(out, rect, roles, anchor):
    assert out.shape[2:] == (W, W)
    n = len(rect)
    index, picks = ownership(rect, roles, anchor)
    raw = q.gather(out, index)
    cell = torch.stack((index % W, index // W), -1)
    center = rect.view(n, -1, 2, 2).mean(2) / q.GRID
    length = ((rect[..., 2:] - rect[..., :2]) / q.GRID).clamp_min(0.01)
    near = vicinity(index, length, picks)
    pos = near == 1.0
    logits = out[:, 0].flatten(1)
    response = torch.where(pos, -logits, logits)
    weight = torch.where(pos, 1.0, (1.0 - near).pow(4))
    count = picks.sum().clamp_min(1)
    focal = (weight * response.sigmoid().square() * F.softplus(response)).sum() / count
    coord = F.smooth_l1_loss(raw[..., 1:3], center - cell - 0.5, beta=0.1, reduction="none")
    size = F.smooth_l1_loss(raw[..., 3:5], length.log(), beta=0.1, reduction="none")
    abs_penalty = ((coord + size).sum(-1) * picks).sum() / count
    overlap = ((1 - giou(q.boxes(raw, index, W), rect)) * picks).sum() / count
    role = (
        F.cross_entropy(raw[..., 5:].transpose(1, 2), roles.long(), ignore_index=-1, reduction="none")
        * picks
    ).sum() / count
    return torch.stack([focal, abs_penalty, overlap, role])


class Batches:
    def __init__(self, pages, arrays):
        self.pages = pages
        self.rect = arrays["boxes"]
        self.roles = arrays["roles"]
        self.choices = torch.nonzero(self.roles >= 0)
        self.steps = 0

    def refill(self):
        order = torch.randperm(len(self.choices), device=self.choices.device)
        self.stream = self.choices.index_select(0, order)
        self.steps = len(order)

    def draw(self):
        slices = []
        remain = BATCH
        while remain:
            if not self.steps:
                self.refill()
            k = min(self.steps, remain)
            slices.append(self.stream[self.steps - k : self.steps])
            remain -= k
            self.steps -= k
        return torch.cat(slices).unbind(-1)

    def objective(self, net):
        page_id, anchor = self.draw()
        crop, boxes = window(
            self.pages.index_select(0, page_id)[:, None], self.rect.index_select(0, page_id), anchor
        )
        with torch.autocast(device_type=crop.device.type, dtype=torch.bfloat16, enabled=crop.is_cuda):
            out = net(crop)
        totals = loss(out, boxes, self.roles.index_select(0, page_id), anchor)
        return totals[0] + totals[1] + totals[2] + 0.6 * totals[3], totals
