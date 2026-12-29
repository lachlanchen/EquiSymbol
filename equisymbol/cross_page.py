"""Compare proposals without modifying how a page is read.

The reader observes projected images. A local decision is the original argmax
over legal Transfer intervals. For a one-page input the evaluator is optional.
No passage rank, text key or target feature enters the comparison.
"""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

D = 768
LIMIT = 128
SIZE = 4 * D + 16


@dataclass(frozen=True)
class Locals:
    start: torch.Tensor
    stop: torch.Tensor
    score: torch.Tensor
    log_p: torch.Tensor
    summary: torch.Tensor


def proposals(z, ends, n, q, columns, match):
    """Given the ordinary padded Transfer states, score all legal local answers.

    The scalar scores at both ends are promoted to double before addition,
    matching the original interval choice. Do not use a global probability to
    break a local tie. Use the first start, then the shorter answer.
    """
    b, seq, _ = z.shape
    dev = z.device
    index = torch.arange(b, device=dev)
    first = q + 2
    sizes = n - first - 1
    positions = torch.arange(columns, device=dev)
    j = positions[None, :] + first[:, None]
    inside = positions[None, :] < sizes[:, None]
    logits = ends.gather(
        1, j.clamp_max(seq - 1).unsqueeze(-1).expand(-1, -1, 2)
    ).double()
    logits = logits.masked_fill(~inside.unsqueeze(-1), -torch.inf)
    left, right = logits.unbind(-1)
    cap = min(columns, LIMIT)
    stop_logit = F.pad(right, (0, cap - 1), value=-torch.inf).unfold(1, cap, 1)
    table = (left.unsqueeze(-1) + stop_logit).reshape(b, -1)
    score, ix = table.max(-1)
    start = ix // cap
    length = 1 + ix % cap
    stop = start + length
    logz = table.logsumexp(-1)
    log_p = score - logz
    if columns > 1:
        runner = table.topk(2, dim=1, sorted=False).values.min(1).values
        margin = (score - runner).clamp_max(32.0)
    else:
        margin = score.new_full((b,), 32.0)
    a = first + start
    y = first + stop - 1
    r = torch.arange(seq, device=dev)[None, :]
    mask = (r >= a[:, None]) & (r <= y[:, None])
    forecast = torch.bmm(
        (mask.float() / length[:, None])[:, None, :], z.float()
    ).squeeze(1)

    def shape(x, k):
        p = x.log_softmax(-1)
        return p[index, k], -(p.exp() * torch.where(inside, p, 0.0)).sum(1)

    p0, h0 = shape(left, start)
    p1, h1 = shape(right, stop - 1)
    info = torch.stack(
        [
            score,
            logz,
            log_p,
            margin,
            left[index, start],
            right[index, stop - 1],
            p0,
            p1,
            h0,
            h1,
            q.float().log(),
            sizes.float().log(),
            length.float().log(),
            start / sizes,
            stop / sizes,
            match,
        ],
        dim=1,
    )
    summary = torch.cat(
        [
            z[:, 0].float(),
            z[index, a].float(),
            z[index, y].float(),
            forecast,
            info.float(),
        ],
        1,
    )
    return Locals(start, stop, score, log_p, summary)


def encode(language, basis, x, n, q, columns, match):
    """Represent raw 1-based ink table addresses, zero is a structural marker."""
    pos = torch.arange(x.shape[1], device=x.device)[None]
    visible = pos < n[:, None]
    segment = (pos >= q[:, None] + 2).long()
    u = F.embedding(x, basis)
    u = torch.where((x == 0)[..., None], language.marker[2], u)
    u[:, 0] = language.marker[1]
    z, logit = language.reader(u, segment, visible)
    return proposals(z, logit, n, q, columns, match)


def overlap(question):
    """Counts on visual identities local to the request."""
    unique = set(question)
    adjacent = set(zip(question, question[1:]))

    def with_page(p):
        return (
            len(unique.intersection(p)) + 3 * len(adjacent.intersection(zip(p, p[1:])))
        ) / (12 + len(p)) ** 0.26

    return with_page


class Judge(nn.Module):
    """Per-proposal evidence for an exact answer, presence and partial credit."""

    def __init__(self):
        super().__init__()
        self.register_buffer("offset", torch.zeros(SIZE))
        self.register_buffer("scale", torch.ones(SIZE))
        self.body = nn.Sequential(
            nn.Linear(SIZE, 384),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(384, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 3),
        )

    def forward(self, summary):
        return self.body(((summary.float() - self.offset) / self.scale).clamp(-10, 10))

    def install(self, values):
        self.load_state_dict(values, strict=True)
        if (
            not all(torch.isfinite(z).all() for z in self.state_dict().values())
            or not (self.scale > 0).all()
        ):
            raise ValueError("Invalid cross-page coefficients")
        return self.requires_grad_(False).eval()


def loss(predicted, target, valid):
    """Window-wise Bernoulli risk and conditional mass of all successful pages."""
    point = F.binary_cross_entropy_with_logits(
        predicted, target.to(predicted.dtype), reduction="none"
    )
    value = (point * point.new_tensor([1, 0.25, 0.25])).sum(-1)
    logistic = (value * valid).sum() / valid.sum().clamp_min(1)
    success = valid & target[..., 0].bool()
    active = success.any(-1)
    scores = predicted[..., 0].masked_fill(~valid, -torch.inf)
    good = scores.masked_fill(~success, -torch.inf)
    # The nonempty neutral element prevents an undefined derivative on pages
    # where no perfect proposal exists. The corresponding loss is exactly zero.
    neutral = torch.zeros_like(good[:, :1]).masked_fill(active[:, None], -torch.inf)
    log_denom = torch.cat((scores, neutral), dim=1).logsumexp(-1)
    log_num = torch.cat((good, neutral), dim=1).logsumexp(-1)
    group = ((log_denom - log_num) * active).sum() / active.sum().clamp_min(1)
    return logistic + group, logistic, group


def decide(logits):
    """Stable argmax of the exact component. No target-dependent switch."""
    if (
        logits.ndim != 2
        or logits.shape[1] != 3
        or not len(logits)
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("Missing proposal or nonfinite judgement")
    return int(logits[:, 0].argmax())


def accepted(value, threshold):
    return bool(threshold is not None and math.isfinite(value) and value >= threshold)
