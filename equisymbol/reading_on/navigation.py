"""A visible answer route has a window and an interval in that window.

The input alphabet is a local table of silhouette images. Every distribution
below conditions on the visible question and all offered pages. References
enter the loss only. There are no reference addresses at inference time.
"""

import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 768
DEPTH = 6
LIMIT = 48


def energy(start, end, bias, lengths):
    """Inclusive intervals in (left, width minus one) order.

    Return normalized log mass for each pair. All lengths must be positive.
    Work is linear in the line length times the fixed span limit.
    """
    columns = start.shape[-1]
    last = F.pad(end, (0, len(bias) - 1)).unfold(-1, len(bias), 1)
    score = start.unsqueeze(-1) + last + bias
    j = torch.arange(columns, device=start.device)[:, None] + torch.arange(
        len(bias), device=start.device
    )
    mask = j < lengths[..., None, None]
    score = score.masked_fill(~mask, -torch.inf)
    return score - torch.logsumexp(score.flatten(-2), dim=-1)[..., None, None]


def pool(values, valid):
    return F.log_softmax(values.masked_fill(~valid, -torch.inf), dim=-1)


def objective(values, prob, latent, want, ntarget, hits, overlaps, valid, alpha):
    """The held direction and the answer positions are supervised targets.

    Multiple positions within any one passage receive the sum of their
    probabilities. Weak examples supervise only the window and (if enabled)
    hidden feature prediction. They do not invent an arbitrary answer span.
    """
    page = pool(values, valid)
    exact = hits.any(-1)
    supported = exact.any(-1)
    weak = (overlaps == overlaps.max(-1, keepdim=True).values) & valid
    eligible = torch.where(supported[:, None], exact, weak)
    loss_place = -torch.logsumexp(page.masked_fill(~eligible, -torch.inf), dim=-1)
    size = (ntarget - 1).view(-1, 1, 1, 1).expand(*prob.shape[:-1], 1)
    joint = page[..., None] + torch.gather(prob, -1, size).squeeze(-1)
    # Avoid differentiating through logsumexp([-inf,...]) on a weak row.
    possible = joint.masked_fill(~hits, -torch.inf).flatten(1)
    sentinel = torch.zeros_like(loss_place).masked_fill(supported, -torch.inf)
    loss_quote = -torch.logsumexp(
        torch.cat([possible, sentinel[:, None]], dim=1), dim=-1
    )
    target = F.normalize(want, dim=-1, eps=1e-8)
    forecast = F.normalize((latent * eligible[..., None]).sum(1), dim=-1, eps=1e-8)
    prediction = 1 - (target * forecast).sum(-1)
    weight = torch.where(supported, 1.0, 0.25)
    terms = torch.stack((loss_place, loss_quote, prediction), dim=1)
    return (weight * (loss_place + loss_quote + alpha * prediction)).mean(), terms


class Navigator(nn.Module):
    def __init__(self, language):
        super().__init__()
        self.language = language
        self.language.requires_grad_(False)
        for block in self.language.reader.body[DEPTH:]:
            block.requires_grad_(True)
        self.language.reader.ends.requires_grad_(True)
        self.length = nn.Parameter(torch.zeros(LIMIT))
        self.focus = nn.Linear(WIDTH, 1)
        self.combine = nn.Sequential(
            nn.Linear(2 * WIDTH, WIDTH), nn.GELU(), nn.LayerNorm(WIDTH)
        )
        self.rank = nn.Linear(WIDTH, 1)
        self.predict = nn.Linear(WIDTH, WIDTH)

    def adapted(self):
        return {k: v for k, v in self.named_parameters() if v.requires_grad}

    def install(self, weights):
        targets = self.adapted()
        if weights.keys() != targets.keys():
            raise ValueError("Wrong evidence reader")
        with torch.no_grad():
            for name, t in targets.items():
                w = weights[name]
                if (
                    w.shape != t.shape
                    or w.dtype != t.dtype
                    or not torch.isfinite(w).all()
                ):
                    raise ValueError("Damaged adaptation")
                t.copy_(w)

    def encode(self, basis, x, n, q):
        """Use the contextual reader directly so its upper layers can learn."""
        position = torch.arange(x.shape[1], device=x.device)[None]
        segment = (position >= q[:, None] + 2).long()
        visible = position < n[:, None]
        cells = F.embedding(x, basis)
        vectors = torch.where((x == 0)[..., None], self.language.marker[2], cells)
        vectors[:, 0] = self.language.marker[1]
        return self.language.reader(vectors, segment, visible)

    def forward(self, basis, x, n, q, columns):
        # Inputs are [start], question, [gap], page, [end], then padding.
        # The returned indices always start at the first pictured page cell.
        z, boundaries = self.encode(basis, x, n, q)
        widths = n - q - 3
        rel = torch.arange(columns, device=x.device)[None, :]
        support = rel < widths[:, None]
        ahead = (rel + q[:, None] + 2).clamp_max(x.shape[1] - 1)
        ends = boundaries.gather(1, ahead[..., None].expand(-1, -1, 2))
        # Pool at the original addresses to avoid moving full-width states twice.
        weight = self.focus(z).squeeze(-1).gather(1, ahead).float()
        chosen = F.softmax(weight.masked_fill(~support, -torch.inf), dim=-1)
        scatter = torch.zeros_like(x, dtype=chosen.dtype).scatter_add(1, ahead, chosen)
        attended = torch.bmm(scatter[:, None], z).squeeze(1)
        hidden = self.combine(torch.cat([z[:, 0], attended], -1))
        value = self.rank(hidden).squeeze(-1).float()
        return value, ends[..., 0], ends[..., 1], self.predict(hidden).float()


def best_route(log_window, log_condition):
    """Return the top page and top complete route separately, stable on ties."""
    evidence = log_window.argmax(-1)
    score = (log_window[..., None, None] + log_condition).flatten(-3)
    mass, address = score.max(-1)
    p, stride = log_condition.shape[-2:]
    route = address // (p * stride)
    start = address // stride % p
    stop = start + address % stride + 1
    return evidence, route, start, stop, mass
