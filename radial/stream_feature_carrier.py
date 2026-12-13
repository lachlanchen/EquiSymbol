"""A lossless, variable-width glyph activation shared across text and camera paths.

One integer field is self-contained for displaying the original image.
Interpreting the 128 features needs the same frozen CPU model. Even a
checksum-valid packet must be described as imported when sent by a user.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import struct
import zlib

import numpy as np
from PIL import Image
import torch

from .stream_brush import GROUP, tile
from .stream_brush_field import DeferredReader
from .stream_brush_carrier import (
    Carrier,
    COUNT,
    LIMIT,
    MAX_PIXELS,
    Q,
    OFFSET,
    _bounded_zlib,
    _raster,
    dimensions,
)
from .stream_folio import Glyph

# Version, total bytes, geometry, flags, explicit intervention or -1,
# length of the compressed last-unit correction, reader identity, logit digest.
_HEAD = struct.Struct("<4sIIIBiH32s32s")
_MAGIC = b"EQV1"
FEATURES = 128
WIDTH = FEATURES + GROUP + 1
_FIXED = _HEAD.size + WIDTH * 4 + 32
_MAX_DELTA = COUNT + 128
MAX_BYTES = _FIXED + _MAX_DELTA + 4 * MAX_PIXELS


def width(count):
    if not isinstance(count, int) or isinstance(count, bool) or not _FIXED + 1 <= count <= MAX_BYTES:
        raise ValueError("Invalid size of feature transfer")
    return 1 << (((count + 3) // 4 - 1).bit_length())


# At most 2^21 signed int32 terms. At each inverse butterfly the bound
# holds again after division. Negation or addition cannot overflow int64.
_MAX_N = width(MAX_BYTES)
assert (_MAX_N << 32) < 1 << 62


def _transform(vector, backwards=False):
    if not isinstance(vector, np.ndarray) or vector.ndim != 1 or vector.dtype != np.int64:
        raise ValueError("Provide an integer Walsh vector")
    n = len(vector)
    if not width(_FIXED + 1) <= n <= _MAX_N or n & (n - 1):
        raise ValueError("Unexpected activation dimension")
    v = np.array(vector, order="C", copy=True)
    b = n << 31 if backwards else 1 << 31
    if v.max() > b or v.min() < -b:
        raise ValueError("Invalid integer range")
    levels = range(n.bit_length() - 1)
    for k in reversed(levels) if backwards else levels:
        m = 1 << k
        pair = v.reshape(-1, 2, m)
        a, b = pair[:, 0], pair[:, 1]
        c = a.copy()
        np.add(a, b, out=a)
        np.subtract(c, b, out=b)
        if backwards:
            if (a & 1).any():
                raise ValueError("Invalid butterfly parity")
            np.right_shift(v, 1, out=v)
    return v


def _from_wire(wire):
    n = width(len(wire))
    return _transform(np.frombuffer(wire.ljust(4 * n, b"\x00"), dtype="<i4").astype(np.int64))


def _to_wire(field):
    plane = _transform(field, True)
    if plane.min() < -(1 << 31) or plane.max() >= 1 << 31:
        raise ValueError("Out of range raster word")
    padded = plane.astype("<i4").tobytes()
    size = struct.unpack_from("<I", padded, 4)[0]
    if width(size) != len(plane) or size > len(padded) or padded[size:].strip(b"\x00"):
        raise ValueError("Unexpected activation padding")
    return padded[:size]


def _hash(v):
    return sha256(v.astype("<i8", copy=False).tobytes()).digest()


def _diff(scores, unit):
    d = scores - unit
    if d.min() < -1 or d.max() > 1:
        raise ArithmeticError("Batched character scores changed beyond a rounding unit")
    return zlib.compress(d.astype("i1").tobytes(), 1) if d.any() else b""


def _restore_delta(plane):
    d = np.frombuffer(_bounded_zlib(plane, COUNT), dtype="i1")
    if d.min() < -1 or d.max() > 1 or not d.any():
        raise ValueError("Invalid last-unit correction")
    return d


@dataclass(frozen=True)
class Plane:
    """Only physical pixels and model features. No inferred character string."""

    glyph: Glyph
    model: bytes
    features: bytes
    blank: bool
    check: bytes
    delta: bytes = b""
    changed: int | None = None

    @property
    def field(self):
        return _from_wire(self.to_bytes())

    def to_bytes(self):
        g = self.glyph
        dimensions(g.width, g.height)
        compressed = zlib.compress(g.rgba, 1)
        packed = len(compressed) < len(g.rgba)
        data = compressed if packed else g.rgba
        n = _FIXED + len(self.delta) + len(data)
        width(n)
        if (
            len(self.model) != 32
            or len(self.check) != 32
            or len(self.features) != 4 * WIDTH
            or len(self.delta) > _MAX_DELTA
        ):
            raise ValueError("Invalid feature lengths")
        header = _HEAD.pack(
            _MAGIC,
            n,
            g.width,
            g.height,
            int(packed) + 2 * int(self.blank),
            self.changed if self.changed is not None else -1,
            len(self.delta),
            self.model,
            self.check,
        )
        raw = header + self.features + self.delta + data
        return raw + sha256(raw).digest()

    @classmethod
    def from_field(cls, v):
        return cls.from_bytes(_to_wire(v))

    @classmethod
    def from_bytes(cls, wire):
        if not isinstance(wire, bytes) or not _FIXED < len(wire) <= MAX_BYTES:
            raise ValueError("Invalid glyph packet")
        magic, n, w, h, flags, edit, k, fp, check = _HEAD.unpack_from(wire)
        if magic != _MAGIC or n != len(wire) or flags > 3 or not -1 <= edit < COUNT or k > _MAX_DELTA:
            raise ValueError("Invalid feature header")
        dimensions(w, h)
        if sha256(wire[:-32]).digest() != wire[-32:]:
            raise ValueError("Glyph packet has changed")
        blank = bool(flags & 2)
        j = _HEAD.size + WIDTH * 4
        features = wire[_HEAD.size : j]
        values = np.frombuffer(features, dtype="<f4")
        if (
            not np.isfinite(values).all()
            or np.abs(values).max() > 1e6
            or (blank and (edit != -1 or any(features) or k))
        ):
            raise ValueError("Invalid visual features")
        if len(wire) <= j + 32 + k:
            raise ValueError("Missing raster")
        delta = wire[j : j + k]
        if k:
            _restore_delta(delta)
        data = wire[j + k : -32]
        count = 4 * w * h
        if flags & 1 and len(data) < count:
            rgba = _bounded_zlib(data, count)
        elif not flags & 1 and len(data) == count:
            rgba = data
        else:
            raise ValueError("Invalid image length")
        glyph = Glyph(w, h, rgba, box=(0, 0, w, h), method="unlabelled")
        return cls(glyph, fp, features, blank, check, delta, None if edit < 0 else edit)


class FeatureCamera:
    """The CPU encoder and decoder share weights. All state between them is explicit."""

    def __init__(self, reader, card):
        if not isinstance(reader, DeferredReader) or reader.model.width != FEATURES:
            raise ValueError("Use the frozen 128-feature CPU projection")
        self.reader = reader
        self.layer = Carrier(reader.letters, reader.threshold, card)

    @classmethod
    def load(cls, path, pin):
        return cls(DeferredReader.load(path, pin), pin)

    @torch.inference_mode()
    def _scores(self, z):
        logits, _ = self.reader.grid.scores(z)
        scaled = torch.round(logits * Q).to(torch.int64).numpy()
        if scaled.min() < -LIMIT or scaled.max() > LIMIT:
            raise ArithmeticError("Projection outside calibrated bounds")
        return scaled

    @torch.inference_mode()
    def planes(self, images):
        """Run the original encoder on a bounded batch, preserving positions."""
        images = list(images)
        if not 1 <= len(images) <= 128:
            raise ValueError("Use 1 to 128 glyphs")
        pixels = 0
        for image in images:
            if not isinstance(image, Image.Image):
                raise ValueError("Expected an image")
            dimensions(*image.size)
            pixels += image.width * image.height
        if pixels > MAX_PIXELS * 8:
            raise ValueError("Split the batch into fewer glyphs")
        records = [tile(im) for im in images]
        good = [i for i, x in enumerate(records) if x is not None]
        live = {}
        if good:
            batch = torch.from_numpy(np.stack([records[i] for i in good]))
            z, style = self.reader.model.features(batch[:, None].float() / 255.0)
            combined = torch.cat((z, style), dim=1).cpu().numpy().astype("<f4", copy=False)
            values = self._scores(z)
            for j, i in enumerate(good):
                d = _diff(values[j], self._scores(z[j : j + 1])[0]) if len(good) > 1 else b""
                live[i] = (combined[j].tobytes(), _hash(values[j]), d)
        empty = (bytes(WIDTH * 4), _hash(np.zeros(COUNT, dtype=np.int64)), b"")
        output = []
        for i, image in enumerate(images):
            features, check, delta = live.get(i, empty)
            g = Glyph.from_image(image, method="unlabelled", box=(0, 0, *image.size))
            output.append(Plane(g, self.layer.fingerprint, features, i not in live, check, delta))
        return output

    def forward(self, image):
        return self.planes([image])[0].field

    def fields(self, folio):
        for cell in folio.cells:
            yield self.forward(cell.original())

    @torch.inference_mode()
    def expand(self, p: Plane):
        """Recover the full, physically editable score field. Reject numerical drift."""
        if p.model != self.layer.fingerprint:
            raise ValueError("This packet needs a different character reader")
        group = False
        probability = 0.0
        if p.blank:
            if any(p.features) or p.changed is not None or p.delta:
                raise ValueError("Invalid blank cell")
            scores = np.zeros(COUNT, dtype=np.int64)
        else:
            h = torch.from_numpy(np.frombuffer(p.features, dtype="<f4").astype("f4", copy=True))
            if h.shape != (WIDTH,) or not torch.isfinite(h).all() or float(h.abs().max()) > 1e6:
                raise ValueError("Invalid visual features")
            scores = self._scores(h[:FEATURES].reshape(1, FEATURES))[0]
            if p.delta:
                scores += _restore_delta(p.delta)
            style = h[FEATURES:].double()
            probability = float(style.softmax(0)[GROUP])
            group = int(style.argmax()) == GROUP
        if scores.min() < -LIMIT or scores.max() > LIMIT or _hash(scores) != p.check:
            raise ValueError("The original score field cannot be reproduced on this reader")
        if p.changed is not None:
            if (
                not isinstance(p.changed, int)
                or isinstance(p.changed, bool)
                or not 0 <= p.changed < COUNT
            ):
                raise ValueError("Unknown intervention")
            scores[p.changed] += OFFSET
        raster = _raster(p.glyph, p.model, group, probability, p.blank)
        return self.layer._interpret(scores, raster, padded=False)

    def inspect(self, field):
        return self.expand(Plane.from_field(field))

    def from_bytes(self, wire):
        return self.expand(Plane.from_bytes(wire))

    def intervene(self, field, character=None):
        plane = Plane.from_field(field)
        self.expand(plane)
        if plane.blank:
            raise ValueError("Cannot reassign blank")
        if character is not None and (
            not isinstance(character, str) or character not in self.layer.indices
        ):
            raise ValueError("Unknown character")
        return replace(plane, changed=self.layer.indices.get(character)).field
