"""Predict an isolated answer before writing its first mark. No serving head."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from equisymbol.visual_dialogue import network as n, prompt
from research.visual_dialogue import common as c, learn

RANK = 8
BOTTLENECK = 128
TEMPERATURE = 0.07
WEIGHT = 0.1
ARMS = ("small", "forecast")


class Predictor(nn.Sequential):
    def __init__(self, dim=2048, rank=BOTTLENECK):
        super().__init__(
            nn.LayerNorm(dim, elementwise_affine=False),
            nn.Linear(dim, rank, bias=False),
            nn.GELU(),
            nn.Linear(rank, dim, bias=False),
        )

    def forward(self, before):
        return F.normalize(super().forward(before.float()), dim=-1)


def answers(turns):
    """Assign equal strings one class, in order of first appearance."""
    keys = {}
    indices = []
    for r in turns:
        y = r["y"]
        if (
            len(y) < 2
            or y[-1] != prompt.END
            or any(not 0 <= i < prompt.PAD for i in y[:-1])
        ):
            raise ValueError("Invalid isolated answer")
        indices.append(keys.setdefault(tuple(y[:-1]), len(keys)))
    if not indices:
        raise ValueError("No training requests")
    return tuple(keys), indices


def targets(unique, indices, device):
    """Center on all sightings, including repeated targets."""
    raw = unique.float().to(device)
    index = torch.tensor(indices, device=device, dtype=torch.long)
    counts = torch.bincount(index, minlength=len(unique))
    if len(counts) != len(raw) or (counts == 0).any():
        raise ValueError("Answer bank and observations do not match")
    mean = (counts[:, None].double() * raw.double()).sum(0) / len(indices)
    z = raw - mean.float()
    lengths = z.norm(dim=1)
    if not (torch.isfinite(lengths).all() and lengths.min() > 1e-7):
        raise ArithmeticError("Degenerate answer key")
    return F.normalize(z, dim=-1).detach(), {
        "min_centered_norm": lengths.min().item(),
        "max_centered_norm": lengths.max().item(),
        "mean_norm": mean.norm().item(),
        "repeated_types": (counts > 1).sum().item(),
    }


@torch.no_grad()
def isolated(trunk, keys):
    """Only the answer symbols, always starting at zero. No end address."""
    if not keys or any(not k or any(not 0 <= i < prompt.PAD for i in k) for k in keys):
        raise ValueError("No envelopes or padding in keys")
    width = learn.ceiling(max(map(len, keys)))
    ids = torch.full((len(keys), width), prompt.PAD, dtype=torch.long)
    for i, k in enumerate(keys):
        ids[i, : len(k)] = torch.as_tensor(k)
    mask = (ids != prompt.PAD).to(trunk.device)
    pos = (
        torch.arange(width, device=trunk.device).view(1, 1, -1).expand(4, len(keys), -1)
    )
    x = n.encode(trunk, {"input_ids": ids.to(trunk.device), "position_ids": pos})
    y = F.normalize(x.float(), dim=-1)
    return (mask[:, :, None] * y).sum(1) / mask.sum(1, keepdim=True)


def encode(trunk, keys, indices, positions=4096):
    groups = []
    for i in sorted(range(len(keys)), key=lambda j: -len(keys[j])):
        if not groups or len(groups[-1]) >= min(
            128, positions // learn.ceiling(len(keys[groups[-1][0]]))
        ):
            groups.append([])
        groups[-1].append(i)
    padded = 0
    table = torch.empty(
        len(keys),
        trunk.language_model.embed_tokens.weight.shape[1],
        device=trunk.device,
    )
    for j, g in enumerate(groups):
        batch = [keys[i] for i in g]
        size = len(g) * learn.ceiling(len(batch[0]))
        if size > positions:
            raise ValueError("Long target")
        padded += size
        table[g] = isolated(trunk, batch)
        if j % 64 == 0 or j + 1 == len(groups):
            print("targets", j + 1, len(groups), padded, flush=True)
    bank, stats = targets(table, indices, trunk.device)
    return bank, dict(
        **stats,
        distinct=len(keys),
        occurrences=len(indices),
        symbols=sum(map(len, keys)),
        padded=padded,
        batches=len(groups),
    )


def last(hidden, starts):
    if (
        not starts
        or len(hidden) != len(starts)
        or min(starts) < 1
        or max(starts) > hidden.shape[1]
    ):
        raise ValueError("Prompt must precede a target")
    return hidden[
        torch.arange(len(starts), device=hidden.device),
        torch.as_tensor(starts, device=hidden.device) - 1,
    ]


class Learner(nn.Module):
    def __init__(self, trunk, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        torch.manual_seed(c.SEED)
        self.reader = n.Update(trunk, rank=RANK).to(trunk.device)
        self.probe = (
            Predictor(trunk.language_model.embed_tokens.weight.shape[1]).to(
                trunk.device
            )
            if arm == "forecast"
            else None
        )

    def optimizer(self):
        groups = [{"params": self.reader.parameters()}]
        if self.probe is not None:
            groups.append({"params": self.probe.parameters()})
        return torch.optim.AdamW(
            groups,
            lr=learn.rate(1),
            betas=(0.9, 0.95),
            weight_decay=0.01,
            fused=next(self.parameters()).is_cuda,
        )

    def step(self, trunk, opt, stream, number, bank, index):
        lr = learn.rate(number)
        opt.param_groups[0]["lr"] = lr
        if self.probe is not None:
            opt.param_groups[1]["lr"] = lr * (0.001 / 0.000075)
        opt.zero_grad(set_to_none=True)
        count = decisions = 0
        totals = torch.zeros(4, dtype=torch.float64, device=trunk.device)
        classes = 0
        comparisons = []
        with self.reader.apply_to(trunk):
            for g, (x, pos, teacher, starts, y) in stream:
                if len(g) != len(starts) or len(g) != len(y):
                    raise ValueError("Inconsistent batch")
                h = n.complete(trunk, x, pos)
                ce, _, _, token = learn.costs(trunk, h, starts, y, teacher)
                totals[0] += ce.detach()
                totals[1] += token.detach()
                loss = ce
                if self.probe is not None:
                    prediction = self.probe(last(h, starts))
                    # The microbatch contributes to the same normalizer as every
                    # other example, irrespective of prompt lengths.
                    branch, correct = partial_loss(
                        prediction, bank, index, count, comparisons
                    )
                    totals[2] += branch.detach()
                    totals[3] += correct
                    loss = loss + WEIGHT * branch
                    classes = len(set(index))
                (loss / learn.EFFECTIVE).backward()
                count += len(starts)
                decisions += sum(map(len, y))
                del h, ce, token, loss
        if count != learn.EFFECTIVE or len(index) != count:
            raise ValueError("Incomplete update")
        norm = torch.nn.utils.clip_grad_norm_(
            self.reader.parameters(), 1, error_if_nonfinite=True
        )
        probe = 0.0
        if self.probe is not None:
            probe = torch.nn.utils.clip_grad_norm_(
                self.probe.parameters(), 1, error_if_nonfinite=True
            ).item()
        opt.step()
        ce, token, contrast_loss, top = totals.tolist()
        row = dict(
            step=number,
            lr=lr,
            labels=decisions,
            ce=ce / count,
            token_nats=token / decisions,
            contrast=contrast_loss / count,
            correct=int(top),
            classes=classes,
            norm=norm.item(),
            predictor_norm=probe,
            **binding(comparisons),
        )
        if not all(math.isfinite(v) for v in row.values()):
            raise ArithmeticError("Nonfinite step")
        return row


def partial_loss(prediction, bank, update, start, save=None):
    if not len(prediction) or start < 0 or start + len(prediction) > len(update):
        raise ValueError("Invalid microbatch extent")
    if min(update) < 0 or max(update) >= len(bank):
        raise ValueError("Invalid class")
    slots = dict.fromkeys(update)
    positions = {i: j for j, i in enumerate(slots)}
    y = torch.tensor(
        [positions[i] for i in update[start : start + len(prediction)]],
        device=prediction.device,
    )
    logits = (prediction @ bank[list(slots)].detach().T) / TEMPERATURE
    if save is not None:
        save.append((logits.detach(), y.detach()))
    return F.cross_entropy(logits, y, reduction="sum"), (
        logits.detach().argmax(-1) == y
    ).sum()


@torch.no_grad()
def binding(parts):
    """Training diagnostic at time of presentation. No results enter the gradient."""
    if not parts:
        return {}
    z = torch.cat([a for a, _ in parts]).double()
    y = torch.cat([b for _, b in parts])
    if len(y) % 2:
        raise ValueError("Incomplete pair")
    j = torch.arange(len(y), device=z.device)
    active = y[0::2] != y[1::2]
    d = z[j, y] - z[j, y[j ^ 1]]
    margin = (d[::2] + d[1::2])[active]
    p = z.softmax(-1)[j, y]
    strong = (p[::2] * p[1::2])[active] > 0.25
    same = active.numel() - len(margin)
    wins = int((margin > 0).sum())
    ties = int((margin == 0).sum())
    assert not (strong & (margin <= 0.0)).any()
    return dict(
        distinct_pairs=len(margin),
        same_pairs=same,
        positive=wins,
        tied=ties,
        negative=len(margin) - wins - ties,
        above_quarter=int(strong.sum()),
        total_margin=margin.sum().item(),
    )
