"""Predict a distribution of visible beginnings at three scales and full resolution.

All grouping tables are derived from the anonymous actions used by the writer.
No teacher, path permutation or extra weights are needed by the deployed reader.
"""

from dataclasses import dataclass
import numpy as np
import torch

from . import surface

LEVELS = (1, 2, 4)
SEED = 1200413
RHO = 0.6


@dataclass(frozen=True)
class Groups:
    key: torch.Tensor
    sizes: torch.Tensor

    @property
    def count(self):
        return self.sizes.numel()

    def pool(self, values):
        return values.new_zeros((len(values), self.count)).scatter_add_(
            1, self.key.expand_as(values), values
        )


@dataclass(frozen=True)
class Hierarchy:
    groups: tuple[Groups, ...]
    singletons: torch.Tensor
    order: torch.Tensor

    @classmethod
    def from_paths(cls, path, offset, stops, *, shuffle=False, device="cpu"):
        # Ended paths repeat their terminal event. Only a terminal can
        # appear in that position in another path with the same prefix.
        pos = np.asarray(offset, dtype=np.int64)
        end = np.r_[pos[1:], len(path)]
        if (
            pos.ndim != 1
            or not 1 <= stops < len(pos)
            or pos[0] != 0
            or np.any(end <= pos)
        ):
            raise ValueError("Nonempty paths with trailing stop events are required")
        order = np.arange(len(pos))
        if shuffle:
            order[:-stops] = np.random.Generator(np.random.PCG64(SEED)).permutation(
                len(pos) - stops
            )
        sample = path[
            np.minimum(pos[:, None] + np.arange(max(LEVELS)), end[:, None] - 1)
        ]
        groups = []
        singles = np.ones(len(order), dtype=np.int64)
        for k in LEVELS:
            _, inv, size = np.unique(
                sample[:, :k], axis=0, return_inverse=True, return_counts=True
            )
            index = inv.reshape(-1)[order]
            if np.any(size[index[-stops:]] != 1):
                raise ValueError("A stop collided with a word")
            singles += size[index] == 1
            groups.append(
                Groups(
                    torch.as_tensor(index, device=device),
                    torch.as_tensor(size, device=device),
                )
            )
        return cls(
            tuple(groups),
            torch.as_tensor(singles, device=device),
            torch.as_tensor(order, device=device),
        )

    @classmethod
    def load(cls, shuffle=False, device="cpu"):
        index = surface.partner()
        return cls.from_paths(
            index.path, index.offset, len(index.stops), shuffle=shuffle, device=device
        )


def conditional(student, teacher, labels, hierarchy):
    """Independent differentiable expression for a batch of small checks."""
    rows = torch.arange(len(labels), device=labels.device)
    logq = student.log_softmax(-1)
    ce = -logq[rows, labels]
    if hierarchy is None:
        return ce
    r = (1 - RHO) * teacher.detach().softmax(-1)
    r[rows, labels] += RHO
    q = logq.exp()
    pairs = [(g.pool(q), g.pool(r)) for g in hierarchy.groups] + [(q, r)]
    affinities = torch.stack([(a.sqrt() * b.sqrt()).sum(-1) for a, b in pairs], 1)
    return ce + (1 - affinities).mean(1)


@torch.no_grad()
def values_and_gradient(student, teacher, labels, hierarchy):
    """Exact symbolic pullback, calculated in binary64 then cast by the caller.

    The output gradient is per position, before any response weighting.
    If G pools masses Q and R, the affinity A adds (q A - q sqrt(R/Q))/2
    to the negative gradient of the affinity at an address of G.
    """
    rows = torch.arange(len(labels), device=labels.device)
    logq = student.to(torch.float64).log_softmax(-1)
    ce = -logq[rows, labels]
    q = logq.exp_()
    grad = q.clone()
    grad[rows, labels] -= 1.0
    correct = q.argmax(1) == labels
    if hierarchy is None:
        return dict(ce=ce, correct=correct), grad
    if (
        teacher is None
        or teacher.shape != student.shape
        or len(hierarchy.order) != q.size(1)
    ):
        raise ValueError("Incompatible teacher or visual alphabet")
    r = teacher.to(torch.float64).softmax(-1).mul_(1 - RHO)
    r[rows, labels] += RHO
    t = r[rows, labels]
    terms = []
    for g in hierarchy.groups:
        a, b = g.pool(q), g.pool(r)
        root = a.mul(b).sqrt_()
        terms.append(root.sum(1))
        # Apply the full-path factor separately to avoid a fourth routing table.
        root.div_(a)
        grad.addcmul_(q, root.index_select(1, g.key), value=-0.125)
        del a, b, root
    full = q.mul(r).sqrt_()
    terms.append(full.sum(1))
    grad.add_(full, alpha=-0.125)
    aff = torch.stack(terms, dim=1)
    grad.addcmul_(q, aff.sum(1, keepdim=True), value=0.125)
    distance = 1 - aff
    # A strict margin beyond rounding noise. This is a sufficient diagnostic
    # on supervised training prefixes, never a test-time measure of truth.
    threshold = hierarchy.singletons[labels] * (1 - (0.5 + (t * (1 - t)).sqrt()).sqrt())
    cert = distance.sum(1) + 1e-10 < threshold
    return dict(
        ce=ce,
        correct=correct,
        levels=distance,
        teacher_target=t,
        certified=cert,
        contradicted=cert & (q[rows, labels] <= 0.5),
    ), grad
