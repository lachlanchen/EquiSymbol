"""Fit picture-to-picture key alignment with protected anchor coordinates.

The serving object has no text inventory. The user of a palette declares its
scope when choosing this layer. Projection is many-to-one. It must never be
used as the storage representation of input or output glyphs.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256
import struct

import numpy as np

# The two counters of distance to a line edge are carried around the map.
INK = 256
MEASURED = 266
WIDTH = 268
D = INK + 2
HEADER = b"eqbrush\x01"
MAXIMUM = 256


def require(test, message):
    if not test:
        raise ValueError(message)


def features(measured):
    x = np.asarray(measured)
    require(
        x.dtype == np.uint8 and x.ndim == 2 and x.shape[1] in (MEASURED, WIDTH), "Use measured ink rows"
    )
    # At index 258 the page sensor stores 255 * tight width/(width+height).
    t = x[:, :INK].astype(np.float64)
    norms = np.linalg.norm(t, axis=1, keepdims=True)
    t /= np.maximum(1.0, norms)
    return np.column_stack((t, x[:, INK + 2].astype("f8") / 255.0, np.ones(len(x))))


def simplex(k):
    """Orthonormal contrasts. H H^T = I - 11^T/k."""
    require(2 <= k <= MAXIMUM, "Use 2 to 256 prototypes")
    h = np.zeros((k, k - 1))
    for j in range(1, k):
        s = 1.0 / np.sqrt(j * (j + 1))
        h[:j, j - 1] = s
        h[j, j - 1] = -j * s
    return h


def solve(anchors, examples, owner):
    """Constrained ridge, returning the solution and diagnostics for an audit."""
    t = features(anchors)
    x = features(examples)
    k = len(t)
    v = simplex(k)
    require(
        np.all(np.any(t[:, :INK] != 0, axis=1)) and np.all(np.any(x[:, :INK] != 0, axis=1)),
        "Empty training shape",
    )
    ix = np.asarray(owner)
    require(
        ix.shape == (len(x),) and ix.dtype.kind in "iu" and set(ix.tolist()) == set(range(k)),
        "Missing or unknown group",
    )
    require(np.linalg.matrix_rank(t) == k, "Dependent prototype constraints")
    y = v[ix]
    a = x.T @ x + np.eye(D)
    right = x.T @ y
    full = np.linalg.solve(a, np.column_stack([right, t.T]))
    base = full[:, : k - 1]
    lift = full[:, k - 1 :]
    dual = np.linalg.solve(t @ lift, v - t @ base)
    w = base + lift @ dual
    err = float(np.max(np.abs(t @ w - v)))
    kkt = float(np.max(np.abs(a @ w - right - t.T @ dual)))
    require(err < 1e-9 and kkt < 1e-8, "Ill-conditioned visual constraints")
    return w, dict(
        constraint=err,
        stationarity=kkt,
        classes=k,
        observations=len(x),
        columns=k - 1,
        mse=float(np.mean(np.sum((x @ w - y) ** 2, axis=1))),
        parameters=int(w.size),
    )


def project(measured, w):
    """Each output column votes in the simplex. The first maximum wins ties."""
    return np.argmax((features(measured) @ w) @ simplex(w.shape[1] + 1).T, axis=1)


def freeze(a):
    a = np.ascontiguousarray(a)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


@dataclass(frozen=True)
class Palette:
    """8-bit columns and canonical, unlabeled sensor measurements."""

    centers: np.ndarray
    codes: np.ndarray
    scales: np.ndarray

    def __post_init__(self):
        for key in ("centers", "codes", "scales"):
            object.__setattr__(self, key, freeze(getattr(self, key)))
        k = len(self.centers)
        require(
            2 <= k <= MAXIMUM and self.centers.shape == (k, MEASURED) and self.centers.dtype == np.uint8,
            "Prototype shape",
        )
        require(
            self.codes.shape == (D, k - 1)
            and self.codes.dtype == np.int8
            and np.all(self.codes >= -127),
            "Quantized basis",
        )
        require(
            self.scales.shape == (k - 1,)
            and self.scales.dtype == np.dtype("<f4")
            and np.all(np.isfinite(self.scales))
            and np.all(self.scales > 0),
            "Invalid scale",
        )
        require(
            np.all(np.any(self.centers[:, :INK], axis=1)) and len(set(map(bytes, self.centers))) == k,
            "Empty or duplicated anchor",
        )
        require(
            np.array_equal(project(self.centers, self.matrix()), np.arange(k)),
            "Quantization changed a prototype",
        )

    @classmethod
    def quantize(cls, centers, w):
        require(w.shape == (D, len(centers) - 1) and np.isfinite(w).all(), "Invalid ridge solution")
        scales = (np.max(np.abs(w), axis=0) / 127).astype("<f4")
        require((scales > 0).all() and np.isfinite(scales).all(), "Nonrepresentable scale")
        c = np.clip(np.rint(w / scales), -127, 127).astype("i1")
        return cls(centers[:, :MEASURED], c, scales)

    @classmethod
    def train(cls, pairs):
        """pairs is an iterable of (one anchor Glyph, iterable of other Glyphs)."""
        from .ink import measure

        rows = sorted(
            ((measure(g)[:MEASURED], tuple(measure(a)[:MEASURED] for a in views)) for g, views in pairs),
            key=lambda pair: bytes(pair[0]),
        )
        require(2 <= len(rows) <= MAXIMUM and all(v for a, v in rows), "Missing observations")
        t = np.stack([r[0] for r in rows])
        x = np.stack([c for a, v in rows for c in v])
        ix = np.repeat(np.arange(len(t)), [len(v) for _, v in rows])
        w, info = solve(t, x, ix)
        return cls.quantize(t, w), info

    def matrix(self):
        return self.codes.astype(np.float64) * self.scales

    def indices(self, measured, mode="align"):
        if mode == "align":
            out = project(measured, self.matrix())
        elif mode == "nearest":
            x, t = features(measured), features(self.centers)
            out = np.argmax(2 * x @ t.T - np.sum(t * t, axis=1), axis=1)
        else:
            raise ValueError("Use align or nearest")
        out[~np.any(measured[:, :INK], axis=1)] = -1
        return out

    def transform(self, measured, mode="align"):
        a = np.asarray(measured)
        require(
            a.ndim >= 2 and a.shape[-1] == WIDTH and a.dtype == np.uint8,
            "Require 268-byte mark measurements",
        )
        out = a.copy().reshape(-1, WIDTH)
        if mode != "raw":
            ix = self.indices(out, mode)
            ok = ix >= 0
            out[ok, :MEASURED] = self.centers[ix[ok]]
        return out.reshape(a.shape)

    def pack(self):
        return b"".join(
            [
                HEADER,
                struct.pack("<H", len(self.centers)),
                self.centers.tobytes(),
                self.codes.tobytes(),
                self.scales.tobytes(),
            ]
        )

    @classmethod
    def unpack(cls, data):
        require(
            isinstance(data, bytes) and data.startswith(HEADER) and len(data) > 10, "Invalid palette"
        )
        k = struct.unpack_from("<H", data, len(HEADER))[0]
        n = len(HEADER) + 2
        end = n + MEASURED * k
        stop = end + D * (k - 1)
        require(2 <= k <= MAXIMUM and len(data) == stop + 4 * (k - 1), "Incorrect palette length")
        return cls(
            np.frombuffer(data[n:end], "u1").reshape(k, MEASURED),
            np.frombuffer(data[end:stop], "i1").reshape(D, k - 1),
            np.frombuffer(data[stop:], "<f4"),
        )

    @classmethod
    def load(cls, path, pin):
        with Path(path).open("rb") as f:
            data = f.read(1 << 18)
        require(
            sha256(data).hexdigest() == pin and len(data) < 1 << 18, "Use authenticated palette bytes"
        )
        return cls.unpack(data)
