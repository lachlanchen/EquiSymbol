"""A candidate-independent optical score for a column about a single subject.

The caller decides whether a page contains that structure. Never bind a shared
name to every token. The RGBA sequence remains intact after a suggestion.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .glyph_pixels import ink_field, stripe, whole_line
from .glyph_sign import center

WIDTHS = (0.85, 1.0, 1.2)
FEATURES = 32


def single_logmass(logp):
    """CTC path sums for exactly one output symbol, excluding the blank.

    Each symbol can appear for one nonempty interval only. State after the
    last frame may be active or ended. The leading-blank state cannot accept.
    """
    if logp.ndim < 2 or logp.shape[-1] < 2 or logp.shape[-2] < 1:
        raise ValueError("Expected a nonempty frame by alphabet table, blank first")
    first = logp[..., 0, :]
    start, run = first[..., 0:1], first[..., 1:]
    done = torch.full_like(run, -torch.inf)
    for t in range(1, logp.shape[-2]):
        p = logp[..., t, :]
        done = torch.logaddexp(run, done) + p[..., 0:1]
        run = torch.logaddexp(start, run) + p[..., 1:]
        start = start + p[..., 0:1]
    return torch.logaddexp(run, done)


def _prob(s):
    e = np.exp(s - s.max())
    return e / e.sum()


def _measure(q):
    top = q.max(1, keepdims=True)
    if not np.isfinite(q).all() or np.any(top <= 0) or np.any(q < 0):
        raise ValueError("Invalid crop probability")
    return np.log1p(q.shape[-1] * q), q / top, (q == top).astype(q.dtype)


@dataclass(frozen=True)
class Observations:
    signs: np.ndarray
    lines: np.ndarray

    def __post_init__(self):
        if self.signs.ndim != 2 or self.signs.shape != self.lines.shape or not self.lines.shape[1]:
            raise ValueError("Expected two optical measurements on the same repertoire")

    def __len__(self):
        return len(self.signs)

    def subset(self, idx):
        return Observations(self.signs[idx], self.lines[idx])

    def features(self):
        if not len(self):
            raise ValueError("No draws")
        a, b = _measure(self.signs), _measure(self.lines)
        common = (np.sqrt(a[1] * b[1]), np.minimum(a[0], b[0]))
        columns = []
        for item in a + b + common:
            columns.extend((item.mean(0), item.max(0), item[-3:].mean(0), item[-1]))
        return np.ascontiguousarray(np.stack(columns, 1))


@dataclass(frozen=True)
class Suggestion:
    spelling: str
    mass: float


class Column:
    def __init__(self, camera, weights=None):
        r = camera.reader
        eye = r.sign.checked.detector
        self.sign = eye.encoder
        self.line = r.line
        self.names = tuple(sorted(set(r.alphabet) | set(eye.letters)))
        self.indices = {k: i for i, k in enumerate(self.names)}
        self.sign_index = np.array([self.indices[k] for k in eye.letters])
        self.line_index = np.array([self.indices[k] for k in r.alphabet])
        if len(set(eye.letters)) != len(self.sign_index) or len(set(r.alphabet)) != len(self.line_index):
            raise ValueError("Classifier alphabet is ambiguous")

        def joined(t):
            return hashlib.sha256("".join(t).encode()).hexdigest()

        self.basis = {
            "sign": joined(eye.letters),
            "line": joined(r.alphabet),
            "union": joined(self.names),
        }
        self.weights = None if weights is None else np.asarray(weights, dtype=np.float64)
        if self.weights is not None and (
            self.weights.shape != (FEATURES,) or not np.isfinite(self.weights).all()
        ):
            raise ValueError("Invalid fusion model")

    @classmethod
    def load(cls, camera, path, expected):
        raw = Path(path).read_bytes()
        if not expected or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Unverified column classifier")
        spec = json.loads(raw)
        model = cls(camera, spec["weights"])
        if model.basis != spec["basis"]:
            raise ValueError("Unverified optical alphabet")
        return model

    @torch.inference_mode()
    def measure(self, stream):
        if len(stream) > 128:
            raise ValueError("Expected a single column")
        n = len(self.names)
        a = np.zeros((len(stream), n), "f8")
        b = np.zeros_like(a)
        ids = []
        tiles = []
        eye_device = next(self.sign.parameters()).device
        line_device = next(self.line.parameters()).device
        for j, cell in enumerate(stream.cells):
            ink = ink_field(cell.original())
            tile = center(ink)
            if tile is None:
                a[j, :] = b[j, :] = 1 / n
                continue
            region = whole_line(ink)
            if region.ink.shape[1] > 8 * region.ink.shape[0]:
                a[j, :] = b[j, :] = 1 / n
                continue
            ids.append(j)
            tiles.append(tile[0])
            for ratio in WIDTHS:
                x = stripe(region, ratio)
                frame = torch.from_numpy(np.pad(x, ((0, 0), (0, -x.shape[1] % 4))))[None, None].to(
                    line_device
                )
                p = self.line.dense(self.line.optical_features(frame))[0].double()
                if p.shape[-1] != len(self.line_index) + 1:
                    raise ValueError("Unexpected blank or repertoire")
                b[j, self.line_index] += single_logmass(p).softmax(-1).cpu().numpy() / len(WIDTHS)
        if ids:
            x = torch.from_numpy(np.stack(tiles)).to(eye_device).float()[:, None] / 255
            p = self.sign(x)[0].double().softmax(-1)
            a[np.ix_(ids, self.sign_index)] = p.cpu().numpy()
        return Observations(a, b)

    def top(self, p, k=5):
        if p.shape != (len(self.names),) or not np.isfinite(p).all():
            raise ValueError("Wrong subject scores")
        return tuple(Suggestion(self.names[j], float(p[j])) for j in np.argsort(-p, kind="stable")[:k])

    def rank(self, features, weights=None):
        w = self.weights if weights is None else weights
        if w is None:
            raise ValueError("No trained weights")
        return self.top(_prob(features @ w))

    def __call__(self, stream):
        if len(stream) == 0:
            return ()
        return self.rank(self.measure(stream).features())
