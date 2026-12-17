"""Read a region or decline it in the same model.

The empty outcome has unnormalized mass one. Each of N real, legal
intervals competes with mass exp(score) / N. A whole-field offset can
therefore learn evidence for presence without changing the order of
locations. This adds no visual symbol and no sentinel image.

The optical and language layers are supplied by the caller. Answer
proposals preserve original pixels and working glyphs. Optional spelling
is an operation on the returned pictures.
"""

from __future__ import annotations
from dataclasses import dataclass
from math import exp, isfinite

import torch

from radial.stream_image_pointer import INTERVAL
from .visual_moments import logits, Attention, BUCKETS
from .visual_runs import MAX_CELLS, CHANNELS
from .uncertain_page import Observation, Reply


def count(sizes: torch.Tensor):
    """Count the legal starts and endpoints without enumerating an interval."""
    n = sizes[:, 1].long()
    w = n.clamp_max(INTERVAL)
    return w * n - (w * (w - 1)) // 2


def risks(scores, sizes, accepted, missing, *, empty=True):
    """One loss per page. Gold entries are unique local addresses or -1 padding.

    The answer-only control uses exactly the same examples but gives the
    missing-evidence rows zero gradient. It has no learned empty outcome.
    """
    if (
        scores.ndim != 2
        or scores.shape[1] % INTERVAL
        or not scores.is_floating_point()
        or sizes.shape != (len(scores), 2)
        or accepted.ndim != 2
        or accepted.shape[0] != len(scores)
        or accepted.dtype != torch.long
        or sizes.dtype != torch.long
        or accepted.shape[1] < 1
        or missing.shape != (len(scores),)
        or missing.dtype != torch.bool
    ):
        raise ValueError("Expected scores and addresses for each complete field")
    address = accepted.long()
    live = address >= 0
    valid = (sizes > 0).all(1) & (sizes.sum(1) <= scores.shape[1] // INTERVAL)
    aligned = missing == ~live.any(1)
    start = address.clamp_min(0) // INTERVAL
    end = start + (address.clamp_min(0) % INTERVAL) + 1
    legal = ((~live) | (end <= sizes[:, 1:])).all(1)
    ordered = address.sort(dim=1).values
    distinct = ((ordered[:, 1:] != ordered[:, :-1]) | (ordered[:, 1:] < 0)).all(1)
    torch._assert_async(
        (valid & aligned & legal & distinct & (address >= -1).all(1)).all(), "Illegal field or answer"
    )
    idx = (address + sizes[:, :1] * INTERVAL).masked_fill(~live, 0)
    # A dummy *finite* value on a missing row avoids differentiating
    # logsumexp over only negative infinities. No passage token is positive there.
    pos = scores.gather(1, idx).masked_fill(~live, -torch.inf).masked_fill(missing[:, None], 0.0)
    true = torch.logsumexp(pos, 1)
    all_real = torch.logsumexp(scores, 1)
    if not empty:
        return (all_real - true).masked_fill(missing, 0.0)
    nosite = count(sizes).to(scores.dtype).log()
    return torch.logaddexp(all_real, nosite) - torch.where(missing, nosite, true)


def summarize(scores, sizes):
    """Columns are the argmax, its log conditional mass and two log odds.

    The last two are log(best single / empty) and log(any site / empty).
    """
    best, where = scores.max(1)
    total = torch.logsumexp(scores, 1)
    null = count(sizes).to(scores.dtype).log()
    return torch.stack((where.to(scores.dtype), best - total, best - null, total - null), 1)


@dataclass(frozen=True)
class Scores:
    start: int
    stop: int
    concentration: float
    evidence: float
    presence: float

    @property
    def missing_probability(self):
        """Model probability under the competing-empty training law only."""
        if self.presence > 0:
            s = exp(-self.presence)
            return s / (1 + s)
        return 1 / (1 + exp(self.presence))


def validate(row, m, n):
    code, peak, ratio, mass = row
    if (
        not all(map(isfinite, row))
        or not float(code).is_integer()
        or peak > 1e-4
        or abs(peak + mass - ratio) > 1e-3
    ):
        raise ArithmeticError("Inconsistent evidence scores")
    i, w = divmod(int(code), INTERVAL)
    if not m <= i < i + w + 1 <= n:
        raise ArithmeticError("Out-of-field interval")
    return Scores(i - m, i + w + 1 - m, min(peak, 0.0), ratio, mass)


class EvidenceAttention(Attention):
    """Recordable on CUDA. Uses the original visual reader's position scores."""

    def _read(self, x, layout, sizes):
        with torch.autocast("cuda", enabled=self.device.type == "cuda", dtype=torch.bfloat16):
            return summarize(logits(self.net, x, layout, sizes).float(), sizes)

    @torch.inference_mode()
    def __call__(self, x, marks, m):
        n = len(x)
        if not 0 < m < n <= MAX_CELLS or marks.shape != (n, CHANNELS):
            raise ValueError("Full request must fit the reading window")
        v = torch.as_tensor(marks, dtype=torch.float32, device=self.device)
        sizes = torch.tensor([[m, n - m]], dtype=torch.long, device=self.device)
        if self.captured:
            r = self.captured[next(k for k in BUCKETS if k >= n)]
            r.x[0, :n].copy_(x)
            r.x[0, n:].zero_()
            r.layout[0, :n].copy_(v)
            r.layout[0, n:].zero_()
            r.sizes.copy_(sizes)
            r.graph.replay()
            summary = r.answer
        else:
            summary = self._read(x[None].to(self.dtype), v[None], sizes)
        return validate(summary[0].tolist(), m, n)


@dataclass(frozen=True)
class Reading:
    """An absent answer carries no locations, placeholder, spelling or pixels."""

    answer: Reply | None
    score: float
    stop: str
    probability_missing: float | None


@dataclass(frozen=True)
class Policy:
    kind: str
    threshold: float | None

    def __post_init__(self):
        if self.kind not in ("always", "concentration", "evidence"):
            raise ValueError("Unknown selection rule")
        if (self.kind == "always") != (self.threshold is None):
            raise ValueError("A calibrated decision needs the corresponding threshold")
        if self.threshold is not None and not isfinite(self.threshold):
            raise ValueError("Threshold must be finite")

    def accept(self, summary: Scores) -> bool:
        return self.kind == "always" or getattr(summary, self.kind) >= self.threshold

    def choose(self, observation: Observation, summary: Scores):
        score = summary.evidence if self.kind == "evidence" else summary.concentration
        prob = summary.missing_probability if self.kind == "evidence" else None
        if not self.accept(summary):
            return Reading(None, score, "no_evidence", prob)
        return Reading(extract(observation, summary), score, "quoted", prob)


def extract(observation: Observation, summary: Scores) -> Reply:
    """Crop first, then optionally use the same visual alphabet as the camera."""
    a, b = summary.start, summary.stop
    field = observation.field
    return Reply(
        field.stream(a, b), field.stream(a, b, proposed=True), a, b, exp(summary.concentration), field
    )


class EvidenceReader:
    """One neural pass to read and decide. Unsupported inputs raise errors.

    An error is always distinct from a learned absence decision. Each
    instance, including its recorded execution buffers, is single-owner.
    """

    def __init__(self, reader, policy: Policy, *, capture=False):
        self.reader = reader
        self.policy = policy
        self.attention = EvidenceAttention(reader.net, capture=capture)

    @torch.inference_mode()
    def propose(self, observation):
        return self.attention(*observation.positions(), len(observation.question))

    @torch.inference_mode()
    def decide(self, observation):
        return self.policy.choose(observation, self.propose(observation))

    @torch.inference_mode()
    def read(self, question, source):
        obs = self.reader.observe(question, source, controls=False)
        return self.decide(obs)
