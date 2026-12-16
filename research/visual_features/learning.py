"""Masked line prediction with a fixed clean visual target and shared sampled alternatives."""

from __future__ import annotations
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from equisymbol.visual_features import Camera, SPAN, KEY, ARMS
from radial.stream_visual_encoder import GLYPH, PAD
from research.line_eye.objective import prepare, cover, mean_among

REAL = 224
EXTRA = 32
DRAWS = 2048
BANDS = 825
PASSES = 24
STEPS = BANDS * PASSES
DIM = 128
COUNTS = (
    "loss",
    "heat",
    "placement",
    "gap",
    "choice",
    "anchor",
    "prediction",
    "observed",
    "visible",
    "hidden",
    "forecast",
    "match",
    "coverage",
    "aux_sites",
    "extras",
)
AVERAGES = 7


def rate(j):
    if not 0 <= j < STEPS:
        raise ValueError("Learning step outside schedule")
    warm = STEPS // 20
    frac = (
        (j + 1) / warm
        if j < warm
        else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (j + 1 - warm) / (STEPS - warm)))
    )
    return 0.002 * frac


def batch_addresses(labels, mapper):
    """Dense, one-based addresses for the nonspace occurrences in original source order.

    labels are 0 for padding, 1 for spaces. mapper is indexed by zero-based print addresses.
    The second matrix chooses within-class alternatives in the original, unshuffled roster.
    """
    lab = np.asarray(labels)
    mapper = np.asarray(mapper, dtype=np.int64)
    if (
        lab.ndim != 2
        or not np.issubdtype(lab.dtype, np.integer)
        or lab.min() < 0
        or lab.max() > len(mapper)
    ):
        raise ValueError("Invalid source labels")
    live = lab > 1
    original = np.zeros_like(lab, dtype=np.int32)
    original[live] = np.arange(1, int(live.sum()) + 1, dtype=np.int32)
    ids = mapper[lab[live].astype(np.int64) - 1]
    order = np.argsort(ids, kind="stable")
    groups, starts, lengths = np.unique(ids[order], return_index=True, return_counts=True)
    row = np.arange(len(order))
    step = np.repeat(lengths, lengths)
    destination = row + step // 2
    destination -= step * (destination >= np.repeat(starts + lengths, lengths))
    moved = np.empty(len(order), dtype=np.int32)
    moved[order] = order[destination]
    assert np.array_equal(ids[moved], ids) and np.array_equal(np.sort(moved), row)
    assert int((moved == row).sum()) == int((lengths == 1).sum())
    shifted = np.zeros_like(original)
    shifted[live] = moved + 1
    return (
        original,
        shifted,
        ids,
        dict(
            classes=len(groups),
            sites=len(ids),
            singletons=int((lengths == 1).sum()),
            moved=int((moved != row).sum()),
        ),
    )


def clean_state(encoder, observations, labels):
    live = labels > 0
    role = torch.where(live, GLYPH, PAD)
    features = observations[(labels - 1).clamp_min(0).long()]
    return encoder(features, role, attend=live)


@torch.no_grad()
def centered(hidden, classes, n, block=8192):
    """Center within physical class before quantization. Include a reserved zero row."""
    if hidden.ndim != 2 or len(hidden) != len(classes) or classes.ndim != 1:
        raise ValueError("Require one class per occurrence")
    total = hidden.new_zeros((n, hidden.size(1)), dtype=torch.float64)
    counts = torch.bincount(classes, minlength=n)
    for j in range(0, len(hidden), block):
        total.index_add_(0, classes[j : j + block], hidden[j : j + block].double())
    means = (total / counts.clamp_min(1).unsqueeze(1)).float()
    out = hidden.new_zeros((len(hidden) + 1, hidden.size(1)), dtype=torch.float16)
    moments = hidden.new_zeros((3,), dtype=torch.float64)
    for j in range(0, len(hidden), block):
        ids = classes[j : j + block]
        x = hidden[j : j + block] - means[ids]
        norm = x.norm(dim=1, keepdim=True)
        live = (counts[ids] > 1)[:, None] & (norm > 1.0e-6)
        out[1 + j : 1 + j + len(ids)] = torch.where(live, x / norm.clamp_min(1.0e-6), 0.0)
        moments[0] += (norm.double() ** 2).sum()
        moments[1] += hidden[j : j + block].double().square().sum()
        moments[2] += live.sum()
    if not torch.isfinite(moments).all() or not torch.isfinite(out).all():
        raise ArithmeticError("Nonfinite reference target")
    return out, dict(
        centered_square=moments[0].item(), total_square=moments[1].item(), informative=int(moments[2])
    )


@dataclass(frozen=True)
class Alternatives:
    features: torch.Tensor
    logq: torch.Tensor
    cdf: torch.Tensor
    mapping: torch.Tensor

    @classmethod
    def build(cls, features, index, counts):
        if (
            len(counts) != len(features)
            or not counts.sum() > 0
            or counts.min() < 0
            or not torch.isfinite(features).all()
        ):
            raise ValueError("Positive counts and finite directions required")
        prob = 0.5 / len(counts) + 0.5 * counts.double() / counts.sum()
        cut = prob.cumsum(0)
        cut[-1] = 1.0
        return cls(features, prob.log().float(), cut, index.long())

    def sample(self, rng, n=DRAWS):
        draws = torch.rand((n,), dtype=self.cdf.dtype, device=self.cdf.device, generator=rng)
        return torch.searchsorted(self.cdf, draws, right=True)


def sampled(keys, truth, alternatives, distractors, scale):
    """Logits conditional on the sampled multiset. Never remove duplicate addresses."""
    bank = alternatives.features
    true_dot = (keys * bank[truth]).sum(dim=-1)
    # Apply one fixed scale to both products. Keep the negative matmul in FP32
    # so that positive and negative scores have the same arithmetic precision.
    with torch.autocast(device_type=keys.device.type, enabled=False):
        dots = keys.float() @ bank[distractors].float().T
    values = true_dot * scale - alternatives.logq[truth]
    others = dots * scale - alternatives.logq[distractors][None, :]
    # Repeated occurrences of the positive prototype must have identical scores.
    others = torch.where(truth[:, None] == distractors[None, :], values[:, None], others)
    logits = torch.cat((values[:, None], others), dim=-1)
    loss = F.cross_entropy(logits, torch.zeros_like(truth), reduction="none")
    return loss, 1.0 - true_dot


class Predict(nn.Module):
    """Training only. Remove the corresponding center features before mixing across the line."""

    def __init__(self):
        super().__init__()
        self.to_hidden = nn.Linear(SPAN, DIM)
        self.mask = nn.Parameter(torch.zeros(DIM))
        self.position = nn.Parameter(torch.randn(48, DIM) * 0.02)
        self.mix = nn.TransformerEncoderLayer(
            DIM, 4, 320, dropout=0.0, batch_first=True, norm_first=True, activation="gelu"
        )
        self.project = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, KEY))

    def forward(self, signals, active, hidden):
        h = self.to_hidden(signals)
        x = torch.where(hidden[..., None], self.mask.to(h), h) + self.position[: h.size(1)].to(h)
        y = self.mix(x, src_key_padding_mask=~active)
        return F.normalize(self.project(y).float(), dim=-1)


class Student(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown arm")
        self.arm = arm
        self.camera = Camera()
        self.predict = Predict()

    def forecast(self, features, active, hidden):
        h = features.detach() if self.arm == "blocked" else features
        return self.predict(h, active, hidden)


def damage(raw, labels, points, rng):
    initial, center, length, hide = prepare(raw, labels, points, rng)

    # Blur across each whole line or leave it sharp. Add low-amplitude sensor noise.
    def uniform(*s):
        return torch.rand(*s, device=raw.device, generator=rng)

    small = F.avg_pool2d(initial[:, None], 2, stride=2)
    smooth = F.interpolate(small, size=raw.shape[1:], mode="bilinear", align_corners=False).squeeze(1)
    mixed = torch.lerp(initial, smooth, uniform(len(raw), 1, 1).square() * 0.93)
    noisy = (mixed + (uniform(*raw.shape) - 0.5) * uniform(len(raw), 1, 1) * 0.13).clamp(0.0, 1.0)
    # The same corruption is used by both the predictor and the main task.
    return cover(noisy, center, length + 2.0, hide), center, length, hide


def loss(student, batch, target, index, bank, rng, n_real=REAL):
    raw, labels, points = batch
    im, cx, length, hide = damage(raw, labels, points, rng)
    score, field = student.camera(im)
    score = score.float()
    b, t = score.shape[:2]
    active = labels > 0
    a, j = torch.nonzero(active, as_tuple=True)
    x = cx[a, j] / 2
    u = x.long()
    slot = labels[a, j].long() - 1
    valid = ~hide[a, j]
    expected = torch.zeros((b, t), device=im.device)
    expected[a, u] = 1.0
    weights = 1 - 0.85 * F.max_pool1d(expected[:, None], 3, stride=1, padding=1).squeeze(1)
    weights[a, u] = valid.float()
    ll = score[..., 0]
    ce = F.binary_cross_entropy_with_logits(ll, expected, reduction="none")
    heat = (weights * (expected - ll.sigmoid()).square() * ce).sum() / valid.sum().clamp(min=1)
    region = score[a, u]
    desired = torch.stack((x - u - 0.5, (length[a, j] / 16.0).log()), -1)
    delta = F.smooth_l1_loss(region[:, 1:3], desired, beta=0.15, reduction="none")
    placement = mean_among(delta[:, 0] + 2 * delta[:, 1], valid)
    gap = slot == 0
    blank = mean_among(
        F.binary_cross_entropy_with_logits(region[:, 3], gap.float(), reduction="none"), valid
    )
    truth = bank.mapping[slot]
    keys = student.camera.key(field[a, u])
    proposal = bank.sample(rng)
    selected, dist = sampled(keys, truth, bank, proposal, student.camera.scale())
    choice = mean_among(selected, valid)
    align = mean_among(dist, valid)
    row = torch.arange(n_real, device=im.device)[:, None]
    z = field[row, (cx[:n_real] * 0.5).long().clamp(0, t - 1)]
    estimated = student.forecast(z, active[:n_real], hide[:n_real])
    latent = target[index.long()].float()
    use = hide[:n_real] & (latent.square().sum(dim=-1) > 0)
    prediction = mean_among(1.0 - (estimated * latent).sum(-1), use)
    total = heat + placement + 0.5 * (blank + choice + align) + prediction
    with torch.no_grad():
        stats = torch.stack(
            (
                total,
                heat,
                placement,
                blank,
                choice,
                align,
                prediction,
                valid.sum(),
                (valid & ~gap).sum(),
                (~valid).sum(),
                use.sum(),
                ((region[:, 3].gt(0) == gap) & valid).sum(),
                (active[:n_real]).sum(),
                hide[:n_real].sum(),
                active[n_real:].sum(),
            )
        )
    return total, stats


def report(sums, n=BANDS):
    return {
        k: float(v) / n if i < AVERAGES else int(v)
        for i, (k, v) in enumerate(zip(COUNTS, sums.tolist(), strict=True))
    }
