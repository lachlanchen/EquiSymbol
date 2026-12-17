"""Training-only transfer to the small grouped reader. All addresses refer to ink."""

from __future__ import annotations

from typing import NamedTuple
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research.grouped_reading import learning as grouped
from research.reading_transfer import batches, interaction, learning as earlier
from . import paths as d, teacher, targets

ARMS = ("full", "conditional", "change")
SEED = 603141
FIELDS = (
    *earlier.FIELDS,
    "guidance",
    "eligible",
    "alignment",
    "positive_alignment",
    "active_pairs",
    "predictor",
)
stationary = grouped.stationary


class Guidance(NamedTuple):
    codes: torch.Tensor
    mass: torch.Tensor
    anchors: torch.Tensor
    direction: torch.Tensor


def assignments(course):
    """Check identity as well as the polarity of every question change."""
    ids = np.full((len(course.rows),), -1, dtype=np.int64)
    ids[course.matches[:, 0]] = np.arange(len(course.matches))
    for plan in course.plans:
        seen = []
        for b in plan:
            if b.pairs:
                indices = np.asarray(b.rows[: 2 * b.pairs]).reshape(-1, 2)
                hit = ids[indices[:, 0]]
                if (hit < 0).any() or not np.array_equal(course.matches[hit], indices):
                    raise ValueError("Transfer requires the two questions in their original order")
                seen.extend(hit)
        if sorted(seen) != list(range(len(course.matches))):
            raise ValueError("A pair was missed or reused")
    return ids


class Signals:
    def __init__(self, course, pin):
        meta, arrays = teacher.load(pin)
        ij, w, _, slot, delta = arrays
        dev = course.device
        self.plans = course.plans
        self.width = course.length
        reverse = assignments(course)
        self.info = dict(
            sha256=pin,
            source=meta["align"],
            total=meta["score"]["overall"]["usable"],
            pairs=meta["score"]["changes"]["pairs"],
        )
        self.labels = torch.tensor(reverse, device=dev)
        self.storage = Guidance(*(torch.tensor(a, device=dev) for a in (ij, w, slot, delta)))
        self.info["bytes"] = sum(q.numel() * q.element_size() for q in (*self.storage, self.labels))

    def __getitem__(self, step):
        e, i = divmod(step, self.width)
        b = self.plans[e][i]
        ids = torch.as_tensor(b.rows, dtype=torch.long, device=self.labels.device)
        pairids = self.labels[ids[: 2 * b.pairs : 2]]
        ij, w, slot, delta = self.storage
        return Guidance(ij[ids], w[ids], slot[pairids], delta[pairids])


def compete(scores, sizes, gold, route, weight, *, condition):
    """Teacher mass is sparse. The denominator always uses all legal student spans.

    Repeated physical intervals appear as separate terms with the same student logit,
    equivalent to a single term weighted by the sum. Padding is never a candidate.
    """
    if (
        scores.ndim != 2
        or scores.shape[1] % d.SPAN
        or route.shape != weight.shape
        or route.ndim != 2
        or gold.ndim != 2
        or gold.shape[0] != scores.shape[0]
        or route.shape[0] != scores.shape[0]
        or sizes.shape != (scores.shape[0], 2)
    ):
        raise ValueError("Expected aligned query, address and teacher tables")
    origin = sizes[:, :1].long() * d.SPAN
    # 0 is always masked because the pictured question occupies at least one position.
    where = (route.long() + origin).masked_fill(route < 0, 0)
    base = scores * 0.5
    supported = base.gather(1, where).isfinite()
    torch._assert_async(
        ((weight >= 0) & weight.isfinite() & ((weight == 0) | supported)).all(),
        "Positive transfer on an illegal span",
    )
    if condition:
        known = (gold.long() + origin).masked_fill(gold < 0, 0)
        active = base.scatter(1, known, -torch.inf)
    else:
        active = base
    by_route = active.gather(1, where)
    keep = by_route.isfinite() & (route >= 0)
    weights = weight.masked_fill(~keep, 0)
    total = weights.sum(1)
    eligible = total > 0
    # Rows with no surviving alternative are evaluated on the original legal support,
    # then zeroed. logsumexp of an empty mask would give a NaN derivative.
    log_normal = torch.logsumexp(torch.where(eligible[:, None], active, base), 1)
    expectation = (weights * by_route.masked_fill(~keep, 0)).sum(1) / total.masked_fill(~eligible, 1)
    return (log_normal - expectation).masked_fill(~eligible, 0), eligible


def displace(hidden, sizes, sites):
    """A passage mark has its own paired question offset in each view."""
    n = 2 * len(sites)
    if not n or n > hidden.size(0) or sites.ndim != 2 or sizes.shape != (hidden.size(0), 2):
        raise ValueError("Incomplete question pairs")
    heights = sizes[:n, 1].view(-1, 2)
    valid = sites >= 0
    torch._assert_async(
        (heights[:, 0] == heights[:, 1]).all() & (sites < heights[:, :1]).all(),
        "Invalid paired coordinates",
    )
    index = sizes[:n, :1].long() + sites.long().clamp_min(0).repeat_interleave(2, dim=0)
    pair = hidden[torch.arange(n, device=hidden.device)[:, None], index].float()
    return targets.center(pair[::2] - pair[1::2], valid[..., None])


def alignment(prediction, direction, sites):
    if prediction.shape != direction.shape or prediction.shape[:2] != sites.shape:
        raise ValueError("Missing change directions")
    norm = direction.norm(dim=-1)
    live = (sites >= 0) & (norm > 0)
    gold = direction / norm.masked_fill(~live, 1)[..., None]
    cosine = (gold * F.normalize(prediction, dim=-1, eps=1e-6)).sum(-1)
    aligned = cosine.masked_fill(~live, 0).sum(1) / live.sum(1).clamp_min(1)
    return aligned, live.any(1)


class Student(nn.Module):
    def __init__(self, net, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Specify full, conditional, or change")
        self.arm = arm
        self.control = grouped.CourseModel(net, "grouped", False)
        self.predictor = None
        if arm == "change":
            rng = torch.Generator(device="cpu").manual_seed(SEED)
            probe = nn.init.orthogonal_(torch.empty(128, 256), generator=rng)
            assert torch.allclose(probe @ probe.T, torch.eye(128), atol=1e-6)
            self.predictor = nn.Parameter(probe.to(next(net.parameters()).device))

    @property
    def net(self):
        return self.control.net

    def optimizer(self):
        opt = self.control.optimizer()
        if self.predictor is not None:
            opt.param_groups[0]["params"].append(self.predictor)
        count = sum(x.numel() for group in opt.param_groups for x in group["params"])
        if count != 1339874 + 32768 * (self.arm == "change"):
            raise ValueError("Different training parameter count")
        return opt


def update(run, optimizer, bank, batch, signals, step, total, arm):
    if arm != run.arm:
        raise ValueError("Wrong continuation")
    page, gold, k = batch
    n = len(gold)
    ij, w, sites, delta = signals
    if len(sites) != k:
        raise ValueError("Signal pairing lost")
    for group in optimizer.param_groups:
        group["lr"] = batches.rate(step, total)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(bank.device.type, dtype=torch.bfloat16, enabled=bank.is_cuda):
        h = run.net.states(page, bank)
        y = run.net.answer(h, page.sizes)
    scores = y.float()
    nll, assignment, margin = interaction.losses(scores, page.sizes, gold, k)
    auxiliary, active = compete(scores, page.sizes, gold, ij, w, condition=arm != "full")
    objective = nll.sum() + assignment.sum() + auxiliary.sum()
    zero = objective.new_zeros(())
    if k and run.predictor is not None:
        x = displace(h, page.sizes, sites)
        agreement, valid = alignment(F.linear(x, run.predictor), delta, sites)
        objective = objective + 4 * (1 - agreement).masked_fill(~valid, 0).sum()
        live = valid.sum()
    else:
        live = zero
        agreement = nll[:0]
    loss = objective / n
    loss.backward()
    gradient = torch.nn.utils.clip_grad_norm_(optimizer.param_groups[0]["params"], 1.0, foreach=True)
    with torch.no_grad():
        slope = run.predictor.grad.norm() if k and run.predictor is not None else zero
        chosen = scores.argmax(1) - page.sizes[:, 0] * d.SPAN
        exact = (chosen[:, None] == gold).any(1)
        both = exact[: 2 * k].view(k, 2).all(1)
        values = torch.stack(
            [
                loss.new_tensor(n),
                loss.new_tensor(k),
                nll.sum(),
                assignment.sum(),
                exact.sum(),
                both.sum(),
                (margin > 0).sum(),
                loss,
                gradient,
                auxiliary.sum(),
                active.sum(),
                agreement.sum(),
                (agreement > 0).sum(),
                live,
                slope,
            ]
        ).double()
        torch._assert_async(values.isfinite().all(), "Non-finite learning step")
    optimizer.step()
    return values


def report(total, n):
    result = earlier.report(total[: len(earlier.FIELDS)], n)
    v = dict(zip(FIELDS, total.tolist(), strict=True))
    result.update(
        guided=int(v["eligible"]),
        cross_entropy=v["guidance"] / max(1, v["eligible"]),
        active_pairs=int(v["active_pairs"]),
        mean_alignment=v["alignment"] / max(1, v["active_pairs"]),
        positive_alignment=int(v["positive_alignment"]),
        mean_predictor_gradient=v["predictor"] / n,
    )
    return result
