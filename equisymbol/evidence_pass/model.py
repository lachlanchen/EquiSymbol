"""Answerability fork. Preserve every tensor of the original interval head."""

import math
import torch
from torch import nn
from torch.nn import functional as F

from equisymbol.phrase_reader import D, HEADS, LOCAL

FORK = 8
DEPTH = 4
RANK = 32


class Update(nn.Module):
    """A zero-initialized low-rank change to a projection."""

    def __init__(self, n, m):
        super().__init__()
        self.left = nn.Linear(n, RANK, bias=False)
        self.right = nn.Linear(RANK, m, bias=False)
        nn.init.kaiming_uniform_(self.left.weight, a=math.sqrt(5))
        nn.init.zeros_(self.right.weight)

    def forward(self, projection, x):
        return projection(x) + self.right(self.left(x))


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = Update(D, D * 3)
        self.out = Update(D, D)
        self.up = Update(D, 4 * D)
        self.down = Update(4 * D, D)
        self.dropout = nn.Dropout(0.1)

    def forward(self, block, x, keep):
        b, p, d = x.shape
        q, k, v = (
            self.qkv(block.qkv, x)
            .view(b, p, 3, HEADS, d // HEADS)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        heads = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        y = self.out(block.out, heads.transpose(1, 2).reshape(b, p, d))
        z = block.norm(x + self.dropout(y))
        return block.norm2(
            z + self.dropout(self.down(block.down, F.gelu(self.up(block.up, z))))
        )


@torch.no_grad()
def shared(reader, field):
    if reader.training or len(reader.layers) != FORK + DEPTH:
        raise ValueError("Use the released 12-layer reader in evaluation mode")
    owner, active, cells = reader.features(field)
    words = field.words.long()
    b, p = words.shape
    total = torch.zeros((b, p, LOCAL), device=cells.device, dtype=torch.float32)
    total.scatter_add_(1, owner[..., None].expand_as(cells), cells.float())
    time = torch.arange(p, device=cells.device).clamp_max(511)
    x = reader.start(reader.book(words) + reader.sequence[time] + reader.fuse(total))
    keep = (words != 1)[:, None, None, :]
    for block in reader.layers[:FORK]:
        x = block(x, keep)
    return x, keep, (cells, owner, active)


class Support(nn.Module):
    def __init__(self):
        super().__init__()
        self.steps = nn.ModuleList(Residual() for _ in range(DEPTH))
        self.head = nn.Linear(D, 1)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def evidence(self, reader, x, keep):
        for step, layer in zip(self.steps, reader.layers[FORK:], strict=True):
            x = step(layer, x, keep)
        return self.head(x[:, 0]).view(-1).float()

    def forward(self, reader, field):
        x, keep, _ = shared(reader, field)
        return self.evidence(reader, x, keep)

    @torch.no_grad()
    def propose(self, reader, field):
        """Evaluate the unchanged visual pointer and the optional logit."""
        if self.training:
            raise ValueError("Use evaluation mode")
        x, keep, info = shared(reader, field)
        t = self.evidence(reader, x, keep)
        for block in reader.layers[FORK:]:
            x = block(x, keep)
        return reader.pick(field, x, *info), t


def objective(score, truth, pairs):
    if not 0 <= pairs <= score.numel() // 2:
        raise ValueError("Invalid pairs")
    yes, no = score[: pairs * 2].view(pairs, 2).unbind(-1)
    order = F.softplus(no - yes).sum()
    binary = F.binary_cross_entropy_with_logits(score, truth.float())
    return binary + 0.5 * order / max(1, pairs), binary, order, (yes > no).sum()


def law(t, log_probability):
    """Joint log probabilities. The last dimension ranges over cuts."""
    return F.logsigmoid(-t), F.logsigmoid(t)[..., None] + log_probability


def calibrated(groups, percent=92):
    """Highest global threshold keeping at least percent in every group.

    Groups contain only scores of correct answers. Boundary ties all pass.
    """
    if not 0 < percent <= 100 or not groups:
        raise ValueError("Expected a nonempty requirement")
    limits = []
    for group in groups:
        if not group or not all(math.isfinite(x) for x in group):
            raise ValueError("Expected finite calibration observations")
        limits.append(sorted(group)[len(group) * (100 - percent) // 100])
    return min(limits)
