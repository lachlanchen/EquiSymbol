"""A question × site interaction objective with linear memory.

The final three axes are questions, sites and hidden channels. The number
of preceding axes is arbitrary. The field must be complete. To compare
layouts of different widths, pool corresponding regions before calling the
objective. Missing observations must not be filled with synthetic zeros.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt
import torch
from ..stream_folio import Folio
from ..stream_scroll import windows
from .evidence import regions


def project(x: torch.Tensor) -> torch.Tensor:
    """Orthogonal projection away from all additive question and site effects."""
    if x.ndim < 3 or min(x.shape[-3:-1]) < 2 or x.numel() == 0 or not x.is_floating_point():
        raise ValueError("Use a complete grid with at least two questions, two sites and one channel")
    if x.dtype in (torch.bfloat16, torch.float16):
        x = x.float()
    response = x - x.mean(-2, keepdim=True)
    return response - response.mean(-3, keepdim=True)


def interactions(x: torch.Tensor) -> torch.Tensor:
    """Isometry of all four-term differences with mean squared norm over distinct pairs."""
    y = project(x)
    q, s = y.shape[-3:-1]
    return y * (2 / sqrt((q - 1) * (s - 1)))


def align(prediction: torch.Tensor, target: torch.Tensor, *, eps: float = 1.0e-6) -> torch.Tensor:
    """Cosine loss per page. Detach a teacher before use if it is held fixed.

    This is one cosine over the concatenated differences. For two questions
    and two sites it equals the original four-term loss with the same floor.
    Both arguments remain differentiable.
    """
    if prediction.shape != target.shape or not isfinite(eps) or eps <= 0:
        raise ValueError("Use matched observations and a positive finite floor")

    def unit(x):
        y = interactions(x).flatten(-3)
        return y / torch.linalg.vector_norm(y, dim=-1, keepdim=True).clamp_min(eps)

    return 1.0 - (unit(prediction) * unit(target)).sum(-1)


def pool(field: torch.Tensor, bounds) -> torch.Tensor:
    """Average each non-overlapping half-open region in the caller's order."""
    if field.ndim < 3 or field.numel() == 0 or not field.is_floating_point():
        raise ValueError("A floating question-by-cell field is required")
    spans = regions(bounds, field.shape[-2])
    # This ordered pass touches each covered cell once. It does not subtract
    # nearly equal large prefix sums to recover the last mark of a long page.
    if field.dtype in (torch.float16, torch.bfloat16):
        field = field.float()
    return torch.stack([field[..., s.start : s.stop, :].mean(-2) for s in spans], dim=-2)


@dataclass(frozen=True)
class Grid:
    """Anonymous hidden states in the coordinate system of the original page."""

    cells: torch.Tensor
    coverage: tuple[int, ...]
    windows: tuple[tuple[int, int], ...]

    def regions(self, bounds):
        return pool(self.cells, bounds)


@torch.inference_mode()
def encode(predictor, questions, page, *, kind="whole") -> Grid:
    """Read any mix of public input types with a PredictiveReader.

    All questions get the same windows, even with different prompt lengths.
    Average overlap at each physical site before pooling by region. This
    function sees the page in full and must not serve as a masked predictor.
    """
    if isinstance(questions, (str, bytes)) or kind not in ("whole", "erased", "effect"):
        raise ValueError("Supply a collection of questions and a valid state kind")
    streams = tuple(predictor.stream(q).blind() for q in questions)
    if len(streams) < 2:
        raise ValueError("Need at least two questions")
    source = predictor.stream(page).blind()
    spans = tuple(windows(max(map(len, streams)), len(source)))
    seen = [0] * len(source)
    for a, b in spans:
        for i in range(a, b):
            seen[i] += 1
    if min(seen) < 1:
        raise ArithmeticError("Uncovered address")
    layers = []
    for q in streams:
        x = None
        for a, b in spans:
            v = predictor.context.encode(q, Folio(source.cells[a:b]), kind=kind)
            if tuple(v.positions) != tuple(range(b - a)) or len(v.values) != b - a:
                raise ValueError("Reader returned different sites")
            if x is None:
                x = v.values.new_zeros((len(source), v.values.shape[-1]))
            x[a:b].add_(v.values)
        layers.append(x / x.new_tensor(seen)[:, None])
    return Grid(torch.stack(layers), tuple(seen), spans)
