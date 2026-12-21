"""Read a natural word as a spatial glyph, without knowing its spelling."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn
from . import answer_region as r, regional_evidence as e

DIR = Path("models/glyph-stream/printed-address")
RULES = ("distribution", "absolute")


def network():
    net = e.Field(True)
    net.finish = nn.Linear(64, 5)
    return net


def load(file):
    from safetensors.torch import load_file

    net = network()
    weights = load_file(str(file), device="cpu")
    if not all(
        v.dtype == torch.float32 and torch.isfinite(v).all() for v in weights.values()
    ):
        raise ValueError("Invalid weights")
    net.load_state_dict(weights, strict=True)
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def raw(net, prepared, hw):
    x = net(*prepared).reshape(math.prod(hw), 5).numpy()
    if not np.all(np.isfinite(x)):
        raise ArithmeticError("Nonfinite location proposal")
    return x


def edges(x, hw):
    """Return the common mass and candidate edges in original image fractions."""
    h, w = hw
    v = np.asarray(x, dtype=np.float64)
    if min(h, w) <= 0 or v.shape != (w * h, 5) or not np.isfinite(v).all():
        raise ValueError("Invalid proposal matrix")
    mass = np.exp(v[:, 0] - np.max(v[:, 0]))
    mass /= mass.sum()
    k = np.arange(w * h)
    centre = (np.column_stack((k % w, k // w)) + r.sigmoid(v[:, 1:3])) / [w, h]
    half = 0.5 * np.maximum(1.0e-4, r.sigmoid(v[:, 3:] - [2.0, 3.0]))
    proposals = np.concatenate((centre - half, centre + half), axis=1)
    return mass, np.clip(proposals, 0.0, 1.0)


def median(p, atoms):
    p = np.asarray(p, dtype=np.float64)
    a = np.asarray(atoms, dtype=np.float64)
    if (
        p.shape != (len(a),)
        or not np.isfinite(a).all()
        or a.shape != (len(p), 4)
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not math.isclose(p.sum(), 1.0, abs_tol=1.0e-12)
        or not np.all((a >= 0) & (a <= 1))
        or np.any(a[:, 2:] <= a[:, :2])
    ):
        raise ValueError("Expected supported rectangles and one common probability law")
    choice = []
    for column in a.T:
        idx = np.argsort(column, kind="stable")
        # A single reference half-mass shared across all four edges.
        cumulative = np.cumsum(p[idx])
        if np.min(np.abs(cumulative - 0.5)) < 1.0e-12:
            return exact_median(p, a)
        j = int(np.searchsorted(cumulative, 0.5, side="left"))
        choice.append(column[idx[j]])
    chosen = np.array(choice)
    if np.any(chosen[:2] >= chosen[2:]):
        # Very close half-mass after summing in four different orders.
        return exact_median(p, a)
    return chosen


def exact_median(p, atoms):
    fractions = [float(w).as_integer_ratio() for w in p]
    unit = max(d for _, d in fractions)
    weights = [n * (unit // d) for n, d in fractions]
    total = sum(weights)
    choice = []
    for edge in atoms.T:
        mass = 0
        for j in np.argsort(edge, kind="stable"):
            mass += weights[j]
            if 2 * mass >= total:
                choice.append(edge[j])
                break
    return np.array(choice)


def enclose(edges, size):
    val = np.asarray(edges)
    if (
        val.shape != (4,)
        or not np.all((val >= 0) & (val <= 1))
        or np.any(val[2:] <= val[:2])
        or min(size) < 1
    ):
        raise ValueError("Invalid output bounds")
    bounds = val * np.tile(size, 2)
    return [
        int(f(x))
        for x, f in zip(
            bounds, [math.floor, math.floor, math.ceil, math.ceil], strict=True
        )
    ]


@dataclass(frozen=True)
class Decision:
    box: list[int]
    peak: list[int]
    fractions: np.ndarray
    probabilities: np.ndarray
    proposals: np.ndarray


def locate(x, hw, size):
    mass, atoms = edges(x, hw)
    chosen = median(mass, atoms)
    return Decision(
        enclose(chosen, size), enclose(atoms[mass.argmax()], size), chosen, mass, atoms
    )


def crop(photo, box):
    if (
        len(box) != 4
        or not all(isinstance(i, int) for i in box)
        or not (
            0 <= box[0] < box[2] <= photo.width and 0 <= box[1] < box[3] <= photo.height
        )
    ):
        raise ValueError("Invalid crop")
    return photo.convert("RGB").crop(tuple(box))
