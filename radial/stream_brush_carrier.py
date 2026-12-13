"""The recognition score and the raster are orthogonal parts of one integer field.

The public value is a rows x 65536 array of signed Walsh coordinates.
A score is expressed in units of 2^-36 before the unnormalized butterfly.
Divide the coordinates by 256 * 2^36 for the original normalized units.
The negative half of each balanced code is implicit. The floating
representation is a visualization, never the source of the inverse.

One layer accepts one image without a character number. A glyph stream
can iterate the layer and release each expanded field before the next.
This is a lossless interface for inspection, not a compact image codec.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import struct
import zlib

import numpy as np
from PIL import Image
import torch

from .stream_brush import Hypothesis, SCALE, decode as decode_names
from .stream_factor_code import Factors
from .stream_field import walsh
from .stream_folio import Glyph, size_ok

SIZE = 65536
COUNT = 24956
Q = 1 << 36
OFFSET = 96 * Q
LIMIT = int(SCALE) * Q
BOUND = 1 << 59
DATA = SIZE - COUNT
PER_ROW = DATA * 4
MAX_PIXELS = 1024 * 1024
# magic, classifier fingerprint, width, height, blank/group, group p,
# raw byte digest, byte encoding and stored raster length.
_HEADER = struct.Struct("<4s32sIIBd32sBI")
_MAGIC = b"EGF1"
_WIRE = b"EGC1"
MAX_ROWS = (_HEADER.size + 4 * MAX_PIXELS + PER_ROW - 1) // PER_ROW
MAX_WIRE = COUNT * 8 + _HEADER.size + 4 * MAX_PIXELS + len(_WIRE) + 32
# Worst case even if every class could receive the positive edit.
assert COUNT * (LIMIT + OFFSET) + DATA * (1 << 31) < BOUND < (1 << 62)


def dimensions(w, h):
    if not size_ok(w, h) or w * h > MAX_PIXELS:
        raise ValueError("Expected an individual glyph of at most 1,048,576 pixels")


def checked_matrix(v):
    if (
        not isinstance(v, np.ndarray)
        or v.dtype != np.int64
        or v.ndim != 2
        or v.shape[1] != SIZE
        or not 0 < len(v) <= MAX_ROWS
    ):
        raise ValueError("A field needs signed 64-bit rows of width 65536")


def _transform(v, inverse):
    """Every intermediate of a forward transform is a signed subset sum.

    Halve immediately on inverse butterflies. Check before division.
    Results from a forward transform have the required parity at each
    step. Work on a copy so that the intercepted activation can be reused.
    """
    checked_matrix(v)
    if inverse:
        if v.min() < -BOUND or v.max() > BOUND:
            raise ValueError("Out of range field")
    else:
        c = v[:, :COUNT]
        d = v[:, COUNT:]
        if c.min() < -LIMIT or c.max() > LIMIT + OFFSET or d.min() < -(1 << 31) or d.max() >= (1 << 31):
            raise ValueError("Out of range coefficients")
    x = np.array(v, order="C", copy=True)
    # Reverse stage order for the exact integer inverse.
    for bit in range(15, -1, -1) if inverse else range(16):
        half = 1 << bit
        pair = x.reshape(-1, 2, half)
        a, b = pair[:, 0], pair[:, 1]
        saved = a.copy()
        np.add(a, b, out=a)
        np.subtract(saved, b, out=b)
        if inverse:
            # a+b and a-b have equal parity.
            if (a & 1).any():
                raise ValueError("Nonintegral inverse")
            np.right_shift(x, 1, out=x)
    return x


def _bounded_zlib(data, n):
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(data, n + 1)
    except zlib.error as exc:
        raise ValueError("Invalid raster payload") from exc
    if len(raw) != n or not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:
        raise ValueError("Raster did not end at the specified size")
    return raw


def _check_scores(scores, blank):
    """An explicit intervention has an unmistakable score range."""
    if scores.dtype != np.int64 or scores.shape != (COUNT,):
        raise ValueError("Wrong character coordinates")
    raised = scores > LIMIT
    if scores.min() < -LIMIT or raised.sum() > 1 or (blank and scores.any()):
        raise ValueError("Unexpected brush score")
    if raised.any():
        idx = int(scores.argmax())
        if not OFFSET - LIMIT <= int(scores[idx]) <= OFFSET + LIMIT:
            raise ValueError("Invalid intervention")
        return idx
    return None


def _raster(glyph, fingerprint, group, prob, blank):
    dimensions(glyph.width, glyph.height)
    if blank and (group or prob != 0.0) or not 0 <= prob <= 1:
        raise ValueError("Invalid detector")
    compressed = zlib.compress(glyph.rgba, 1)
    use = int(len(compressed) < len(glyph.rgba))
    body = compressed if use else glyph.rgba
    flag = 1 if blank else 2 if group else 0
    return (
        _HEADER.pack(
            _MAGIC,
            fingerprint,
            glyph.width,
            glyph.height,
            flag,
            prob,
            sha256(glyph.rgba).digest(),
            use,
            len(body),
        )
        + body
    )


def _expand(scores, stored):
    n = (len(stored) + PER_ROW - 1) // PER_ROW
    if not 1 <= n <= MAX_ROWS:
        raise ValueError("Too many blocks")
    v = np.zeros((n, SIZE), dtype=np.int64)
    v[0, :COUNT] = scores
    v[:, COUNT:] = np.frombuffer(stored.ljust(n * PER_ROW, b"\0"), "<i4").reshape(n, DATA)
    return _transform(v, False)


@dataclass(frozen=True)
class Inspection:
    reading: Hypothesis
    changed: int | None
    coefficients: np.ndarray
    raster: bytes

    @property
    def logits(self):
        return self.coefficients.astype("f8") / Q

    @property
    def field(self):
        """Rebuild the exact interoperable activation from the two projections."""
        return _expand(self.coefficients, self.raster)

    def to_bytes(self):
        """Transport the inverse coefficients with a corruption check.

        This hash establishes byte integrity only. An imported activation
        is never an authenticated prediction.
        """
        message = _WIRE + self.coefficients.astype("<i8", copy=False).tobytes() + self.raster
        return message + sha256(message).digest()


class Carrier:
    """Only the alphabet, classifier identity and threshold are needed on readout."""

    def __init__(self, letters, threshold, card):
        self.letters = tuple(letters)
        if (
            len(self.letters) != COUNT
            or len(set(self.letters)) != COUNT
            or not all(isinstance(c, str) and len(c) == 1 for c in self.letters)
        ):
            raise ValueError("Incorrect classifier alphabet")
        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError("Invalid threshold")
        self.threshold = threshold
        self.codes = Factors(COUNT, SIZE)
        self.indices = {v: i for i, v in enumerate(self.letters)}
        check = bytes.fromhex(card)
        if len(check) != 32:
            raise ValueError("Expected model SHA-256")
        self.fingerprint = sha256(
            check
            + "".join(self.letters).encode()
            + struct.pack("<d", -1 if threshold is None else threshold)
        ).digest()

    def compose(self, glyph, logits, *, group=False, probability=0.0):
        """Compose a fresh field. No glyph metadata or suggested text enters it."""
        blank = logits is None
        scores = np.zeros(COUNT, dtype=np.int64)
        if not blank:
            data = np.asarray(logits, dtype="f8")
            if (
                data.shape != (COUNT,)
                or not np.isfinite(data).all()
                or (np.abs(data) > SCALE + 1.0e-12).any()
            ):
                raise ValueError("Expected the learned bounded cosine scores")
            scores[:] = np.rint(data * Q)
        return _expand(scores, _raster(glyph, self.fingerprint, group, probability, blank))

    def capture(self, prediction):
        """Convert an intercepted unedited optical field without the encoder."""
        if prediction.field is None:
            if prediction.decision != "blank":
                raise ValueError("Enable field=True in the reader")
            return self.compose(prediction.glyph, None)
        f = prediction.field
        if f.dtype != torch.float64 or f.shape != (SIZE,) or f.device.type != "cpu":
            raise ValueError("Wrong real field")
        values = walsh(f.detach().reshape(1, SIZE))[0, :COUNT].numpy()
        return self.compose(
            prediction.glyph, values, group=prediction.group, probability=prediction.multiple
        )

    def _interpret(self, scores, stored, *, padded):
        if len(stored) < _HEADER.size:
            raise ValueError("Missing glyph header")
        magic, fp, w, h, flag, p, check, method, length = _HEADER.unpack_from(stored)
        if magic != _MAGIC or fp != self.fingerprint:
            raise ValueError("Different alphabet or model")
        dimensions(w, h)
        if flag not in (0, 1, 2) or not 0 <= p <= 1 or (flag == 1 and p != 0.0):
            raise ValueError("Invalid detector record")
        blank = flag == 1
        changed = _check_scores(scores, blank)
        used = _HEADER.size + length
        extra = len(stored) - used
        if not 0 <= extra < PER_ROW or (extra and (not padded or stored[used:].strip(b"\0"))):
            raise ValueError("Wrong number of data coordinates")
        stored = stored[:used]
        body = stored[_HEADER.size :]
        size = w * h * 4
        if method == 1 and length < size:
            raw = _bounded_zlib(body, size)
        elif method == 0 and length == size:
            raw = body
        else:
            raise ValueError("Malformed image plane")
        if sha256(raw).digest() != check:
            raise ValueError("Damaged image plane")
        glyph = Glyph(w, h, raw, box=(0, 0, w, h), method="unlabelled")
        if blank:
            result = Hypothesis(glyph, None, (), (), 0.0, 0.0, False, "blank")
        else:
            x = torch.from_numpy(scores).double() / Q
            # Role of a tie is stable in the original class order.
            rank = x.argsort(descending=True, stable=True)[:5]
            guesses = tuple(decode_names(self.letters, self.codes, rank.tolist()))
            post = x.softmax(dim=0)[rank].tolist()
            certainty = post[0] * (1 - p)
            group = flag == 2
            accept = self.threshold is not None and certainty >= self.threshold and not group
            verdict = "group" if group else "reading" if accept else "uncertain"
            if changed is not None:
                verdict = "edited"
                accept = True
            result = Hypothesis(
                glyph, guesses[0] if accept else None, guesses, tuple(post), certainty, p, group, verdict
            )
        scores.setflags(write=False)
        return Inspection(result, changed, scores, stored)

    def inspect(self, field):
        """Recover all projections using only the integer activation."""
        v = _transform(field, True)
        if v[1:, :COUNT].any():
            raise ValueError("A continuation contains scores")
        body = v[:, COUNT:]
        if body.min() < -(1 << 31) or body.max() >= (1 << 31):
            raise ValueError("Raster overflow")
        return self._interpret(v[0, :COUNT].copy(), body.astype("<i4").tobytes(), padded=True)

    def from_bytes(self, wire):
        if (
            not isinstance(wire, bytes)
            or not len(_WIRE) + COUNT * 8 + _HEADER.size < len(wire) <= MAX_WIRE
            or wire[: len(_WIRE)] != _WIRE
            or sha256(wire[:-32]).digest() != wire[-32:]
        ):
            raise ValueError("Damaged glyph carrier")
        q = np.frombuffer(wire, "<i8", count=COUNT, offset=len(_WIRE)).astype(np.int64, copy=True)
        return self._interpret(q, wire[len(_WIRE) + COUNT * 8 : -32], padded=False)

    def _direction(self, index):
        # Character direction at address i equals (-1)^popcount(i & j).
        m = self.codes
        a, b = divmod(index, m.side)
        u = m.parity[a & m.columns]
        v = m.parity[b & m.columns]
        return (1 - 2 * (u[:, None] ^ v).astype(np.int64)).reshape(SIZE)

    def intervene(self, field, codepoint=None):
        """Add a single class direction, replace it, or undo with None."""
        view = self.inspect(field)
        if view.reading.decision == "blank":
            raise ValueError("Cannot reassign a blank cell")
        x = field.copy()
        if view.changed is not None:
            x[0] -= OFFSET * self._direction(view.changed)
        if codepoint is not None:
            if not isinstance(codepoint, str) or codepoint not in self.indices:
                raise ValueError("The target is outside the classifier alphabet")
            x[0] += OFFSET * self._direction(self.indices[codepoint])
        return x


class Camera:
    def __init__(self, reader, card):
        self.reader = reader
        self.layer = Carrier(reader.letters, reader.threshold, card)

    def forward(self, image: Image.Image):
        if not isinstance(image, Image.Image):
            raise ValueError("Expected an image")
        dimensions(*image.size)
        return self.layer.capture(self.reader.read(image, field=True))

    def fields(self, folio):
        for glyph in folio.cells:
            yield self.forward(glyph.original())
