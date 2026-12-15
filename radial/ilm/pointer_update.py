"""Preserve the first position head and fit only its visual correction."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch.nn import functional as F
from safetensors.torch import save

from .refinement import DENSE, KEY, WIDTH, Refinement, checked


def base(model):
    """The two tensors share storage with the unmodified visual writer."""
    if model.start.bias is not None or model.slots.bias is not None:
        raise ValueError("The original position factors must be linear")
    left = model.start.weight.detach()
    right = model.slots.weight[:DENSE].detach()
    if left.shape != (DENSE, WIDTH) or right.shape != (DENSE, KEY):
        raise ValueError("Expected the original control pen")
    return left, right


@dataclass(frozen=True)
class Relative(Refinement):
    first: torch.Tensor
    second: torch.Tensor

    def __post_init__(self):
        super().__post_init__()
        # The control parameters remain owned by the writer.
        check = Refinement(self.gate, self.offset, self.first, self.second)
        if check.rank != DENSE or self.rank != 4:
            raise ValueError("Need the original position head and a rank-four correction")

    def logits(self, state, source):
        gate, delta = super().logits(state, source)
        old = F.linear(state, self.first) @ F.linear(source, self.second).transpose(1, 2)
        return gate, old / sqrt(DENSE) + delta

    def to(self, device):
        if self.first.device != torch.device(device):
            raise ValueError("Move the writer and rebind the correction")
        return self

    def export(self):
        return encode(self, "relative")


def encode(head, rule):
    """Names in the archive separate a correction from an absolute replacement."""
    values = {"gate": head.gate, "offset": head.offset}
    if rule in ("relative", "absolute") and head.rank == 4:
        values.update({rule + "_left": head.left, rule + "_right": head.right})
    elif rule != "shared" or head.rank != DENSE:
        raise ValueError("Expected a 385-weight gate or a 2945-weight update")
    return save({k: v.detach().cpu().contiguous() for k, v in values.items()})


def bind(model, filename, digest):
    """Check the update by digest. Never copy the original position weights."""
    w = checked(filename, digest)
    first, second = base(model)
    if not {"gate", "offset"} <= w.keys():
        raise ValueError("Missing the drawing decision")
    gate, offset = (w.pop(k).to(first.device) for k in ("gate", "offset"))
    if not w:
        return Refinement(gate, offset, first, second)
    for tag in ("absolute", "relative"):
        names = [tag + "_left", tag + "_right"]
        if w.keys() == set(names):
            x, y = (w[k].to(first.device) for k in names)
            if x.ndim != 2 or len(x) != 4:
                raise ValueError("Expected four dimensions")
            if tag == "absolute":
                return Refinement(gate, offset, x, y)
            return Relative(gate, offset, x, y, first, second)
    raise ValueError("Unknown position update")


class Moments:
    """One sample per gate-positive drawing, giving one vote to the entire page."""

    def __init__(self, device, width=WIDTH, key=KEY):
        self.xx = torch.zeros((width, width), dtype=torch.float64, device=device)
        self.yy = torch.zeros((key, key), dtype=torch.float64, device=device)
        self.n = torch.zeros((), dtype=torch.long, device=device)

    @torch.no_grad()
    def add(self, q, k, active, allowed):
        if (
            q.ndim != 3
            or k.ndim != 3
            or q.shape[0] != k.shape[0]
            or q.shape[:2] != active.shape
            or k.shape[:2] != allowed.shape
            or active.dtype != torch.bool
            or allowed.dtype != torch.bool
        ):
            raise ValueError("Use matched batches of active queries and visible cells")
        counts = allowed.sum(1)
        alive = active & (counts > 0)[:, None]
        x = q.double().masked_fill(~alive[:, :, None], 0).flatten(0, 1)
        y = k.double().masked_fill(~allowed[:, :, None], 0)
        lengths = counts.double().clamp_min(1)
        y = y - y.sum(1, keepdim=True) / lengths[:, None, None]
        y = y.masked_fill(~allowed[:, :, None], 0)
        pairs = alive.sum(1)
        y = (y * (pairs / lengths).sqrt()[:, None, None]).flatten(0, 1)
        self.xx.addmm_(x.T, x)
        self.yy.addmm_(y.T, y)
        self.n += pairs.sum()

    def matrices(self):
        n = int(self.n)
        if not n:
            raise ValueError("No active queries")
        return self.xx.cpu() / n, self.yy.cpu() / n


def root_pair(m, ridge=1e-5):
    a = m.detach().cpu().double()
    if (
        a.ndim != 2
        or a.size(0) != a.size(1)
        or not a.numel()
        or not a.isfinite().all()
        or not torch.allclose(a, a.T)
        or not 0 < ridge < 1
    ):
        raise ValueError("Need finite symmetric second moments and positive damping")
    d, v = torch.linalg.eigh((a + a.T) * 0.5)
    damping = a.diag().mean() * ridge
    if damping <= 0 or d.min() < -damping:
        raise ValueError("Degenerate or indefinite second moment")
    s = (d + damping).sqrt()
    if not (s > 0).all():
        raise ValueError("Singular regularized moment")
    return (
        (v * s) @ v.T,
        (v / s) @ v.T,
        dict(damping=float(damping), condition=float((s[-1] / s[0]) ** 2)),
    )


def solve(target, xx, yy, rank=4):
    """Minimize the regularized squared error under independent query and key moments."""
    a = target.cpu().detach().double()
    if (
        a.ndim != 2
        or a.shape != (len(xx), len(yy))
        or isinstance(rank, bool)
        or not isinstance(rank, int)
        or not 1 <= rank <= min(a.shape)
        or not a.isfinite().all()
    ):
        raise ValueError("Incompatible rank and matrix dimensions")
    p, p_inv, p_stats = root_pair(xx)
    q, q_inv, q_stats = root_pair(yy)
    d = p @ a @ q
    u, s, vh = torch.linalg.svd(d, full_matrices=False)
    root = s[:rank, None].sqrt()
    left = (root * (u.T[:rank] @ p_inv)).float().contiguous()
    right = (root * (vh[:rank] @ q_inv)).float().contiguous()
    residual = left.double().T @ right.double() - a
    square = float(s.square().sum())
    ideal = float(s[rank:].square().sum())
    measured = float((p @ residual @ q).square().sum())
    if abs(measured - ideal) > 1e-6 * max(1e-24, square):
        raise ArithmeticError("Unstable weighted position factors")
    return (
        left,
        right,
        dict(
            query=p_stats,
            keys=q_stats,
            rank=rank,
            energy=square,
            tail=ideal,
            rounded_tail=measured,
            weighted_fraction=1 - ideal / square if square else 1.0,
            raw_error=float(residual.norm()),
        ),
    )
