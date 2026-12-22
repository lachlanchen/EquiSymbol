"""Bounded re-reading of the original ink, given a field and an anonymous reply."""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
import cv2
import numpy as np
from safetensors.torch import load_file
import torch

from . import glyph_query as g, word_vision as optical

WEIGHTS = Path("models/glyph-stream/return-original/reader.safetensors")
BATCH = 32
CAP = math.log(9.0)


def matcher():
    net = optical.Matcher()
    del net.study
    del net.frame
    return net


def load(*, sha, path=WEIGHTS, device="cpu", parent=False):
    if sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError("Different optical weights")
    net = matcher()
    weights = load_file(str(path), device="cpu")
    if parent:
        for k in ("study.weight", "study.bias", "frame"):
            del weights[k]
    for v in weights.values():
        if not torch.isfinite(v).all():
            raise ValueError("Non-finite optical weights")
    net.load_state_dict(weights)
    return net.eval().requires_grad_(False).to(device=device)


def correction(dot):
    """Both reciprocal arguments are finite on the clipped unit interval."""
    value = np.asarray(dot, dtype=np.float64)
    if not np.isfinite(value).all() or np.any(np.abs(value) > 1.0001):
        raise ValueError("Expected unit-vector inner products")
    offset = 16.0 * (value - 0.5)
    change = np.logaddexp(offset + CAP, 0.0) - np.logaddexp(offset, CAP)
    return np.clip(change, -CAP, CAP)


def region_view(grey, reduced=False):
    """Keep original page coordinates even when scoring a lower-resolution control."""
    if grey.ndim != 2 or grey.dtype != np.uint8 or 0 in grey.shape:
        raise ValueError("Expected a greyscale photograph")
    h, w = grey.shape
    if reduced and max(h, w) > 640:
        factor = 640 / max(h, w)
        shape = (max(1, round(w * factor)), max(1, round(h * factor)))
        return cv2.resize(grey, shape, interpolation=cv2.INTER_AREA)
    return grey


def remap(boxes, original, shape):
    if tuple(original) == tuple(shape):
        return boxes
    A = np.array((shape[1], shape[0], shape[1], shape[0]), dtype=np.int64)
    B = np.array((original[1], original[0], original[1], original[0]), dtype=np.int64)
    return (np.asarray(boxes, dtype=np.int64) * A + [0, 0, B[2] - 1, B[3] - 1]) // B


@dataclass(frozen=True)
class Match:
    winner: int
    base: int
    score: float
    move: float
    active: bool
    visited: int
    padded: int
    remaining_upper: float | None
    order: np.ndarray
    values: np.ndarray

    def compact(self):
        return dict(
            choice=self.winner,
            initial=self.base,
            score=self.score,
            change=self.move,
            rechecked=self.active,
            visited=self.visited,
            padded=self.padded,
            remaining_upper=self.remaining_upper,
        )


def locate(first, compare, *, complete=False):
    """First maximum in *original* order. Full batches, no top-k restriction."""
    first = np.asarray(first, np.float64)
    if first.ndim != 1 or not len(first) or not np.isfinite(first).all():
        raise ValueError("Expected finite location scores")
    count = len(first)
    order = np.argsort(-first, kind="stable")
    winner = base = int(order[0])
    if compare is None:
        return Match(
            base,
            base,
            float(first[base]),
            0.0,
            False,
            0,
            0,
            None,
            order[:0],
            np.empty(0, np.float64),
        )
    value = -math.inf
    values = np.empty(count, np.float64)
    stop = None
    for start in range(0, count, BATCH):
        end = min(start + BATCH, count)
        trial = order[start:end]
        ids = (
            trial
            if len(trial) == BATCH
            else np.pad(trial, (0, BATCH - len(trial)), mode="edge")
        )
        bump = correction(compare(ids))
        if bump.shape != (BATCH,):
            raise ValueError("Expected a complete batch")
        scores = first[trial] + bump[: len(trial)]
        values[start:end] = scores
        v = float(np.max(scores))
        w = int(np.min(trial[scores == v]))
        if v > value or (v == value and w < winner):
            winner, value = w, v
        if end < count and not complete:
            upper = float(first[order[end]] + CAP)
            if upper < value:
                stop = upper
                break
    if complete:
        dense = np.empty_like(first)
        dense[order] = values
        if int(dense.argmax()) != winner:
            raise ArithmeticError("Tie order changed")
    return Match(
        winner,
        base,
        value,
        float(value - first[winner]),
        True,
        end,
        start + BATCH,
        stop,
        order[:end],
        values[:end],
    )


@torch.inference_mode()
def vectors(net, tiles):
    if tiles.ndim != 3 or tiles.dtype != np.uint8 or tiles.shape[1:] != (g.H, g.W):
        raise ValueError("Expected a batch of native greyscale strips")
    device = next(net.parameters()).device
    x = torch.as_tensor(np.ascontiguousarray(tiles), device=device)
    out = net(x[:, None]).detach().cpu().numpy()
    if out.dtype != np.float32 or not np.isfinite(out).all():
        raise ArithmeticError("Invalid encoded original")
    return out


class Page:
    def __init__(self, net, grey, boxes, *, reduced=False):
        self.net = net
        self.original = grey.shape
        self.grey = region_view(grey, reduced)
        self.bounds = remap(boxes, self.original, self.grey.shape)

    def find(self, scores, strip, *, complete=False):
        if len(scores) != len(self.bounds):
            raise ValueError("Region count changed")
        if strip is None:
            return locate(scores, None, complete=complete)
        q = vectors(self.net, strip[None])[0].astype(np.float64)

        def compare(indices):
            batch = np.stack([g.word(self.grey, self.bounds[i]) for i in indices])
            readings = vectors(self.net, batch)
            return np.sum(
                np.multiply(readings, q[None], dtype=np.float64),
                axis=1,
                dtype=np.float64,
            )

        return locate(scores, compare, complete=complete)
