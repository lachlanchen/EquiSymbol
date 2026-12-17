"""Read one complete page from compressed bytes. Keep actual source ink.

The learned components are those of AlphabetReader. Collect a common
grayscale plane and carry it through to the requested evidence. A bounded
discard in the first-occurrence calculation applies only to the question
features. Callers can ask for the dense calculation with sparse=False.
"""

from __future__ import annotations

import ctypes as c
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from struct import unpack_from
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from radial.stream_folio import Folio, Glyph, PIXELS, size_ok
from .alphabet_attention import AlphabetReader
from .alphabet_lines import Print, library
from .lines import MAX_BANDS, MAX_NORMALIZED
from .uncertain_page import Field, image, MAX_OUTPUT, Observation
from .visual_runs import CHANNELS, expected, MAX_CELLS


@lru_cache(maxsize=1)
def bind():
    directory = Path(__file__).parent
    paths = [directory / (stem + ".cpp") for stem in ("flow_planes", "flow_runs", "visual_runs")]
    flags = [
        "-O3",
        "-std=c++17",
        "-fPIC",
        "-shared",
        "-march=native",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Werror",
    ]
    with TemporaryDirectory(prefix="page-flow-") as d:
        exe = Path(d) / "flow.so"
        subprocess.run(["g++", *flags, *paths[:2], "-ldeflate", "-o", exe], check=True)
        lib = c.CDLL(str(exe))
        p, i = c.c_void_p, c.c_int
        for function, args in (
            (lib.grayscale, [c.c_char_p, c.c_size_t, p, i, i]),
            (lib.sample_bands, [p, i, i, p, i, p, i]),
            (lib.extract, [p, i, i, p, i, p, c.c_size_t]),
            (lib.sparse_runs, [p, i, i, p, p]),
        ):
            function.argtypes, function.restype = args, i
        info = dict(
            flags=flags,
            sources={f.name: sha256(f.read_bytes()).hexdigest() for f in paths},
            executable=sha256(exe.read_bytes()).hexdigest(),
            bytes=exe.stat().st_size,
        )
        return lib, info


def unpack(raw):
    """Return the authorized image and its shared plane if opaque gray."""
    if isinstance(raw, bytes) and 57 <= len(raw) <= 24 << 20 and raw.startswith(b"\x89PNG\r\n\x1a\n"):
        w, h = unpack_from(">II", raw, 16)
        if size_ok(w, h) and max(w, h) <= 16384:
            field = np.empty((h, w), np.uint8)
            if bind()[0].grayscale(raw, len(raw), field.ctypes.data, w, h):
                return Image.fromarray(field), field, "gray_png"
    im = image(raw)
    if im.mode == "L":
        return im, np.asarray(im), "standard_gray"
    return im, None, "standard_color"


def _plane(plane):
    if (
        not isinstance(plane, np.ndarray)
        or plane.ndim != 2
        or not plane.flags.c_contiguous
        or plane.dtype != np.uint8
        or not size_ok(*plane.shape)
    ):
        raise ValueError("Expected a contiguous bounded intensity image")


def bands(plane):
    _plane(plane)
    ink = np.empty_like(plane)
    adjusted = np.zeros_like(plane)
    boxes = np.empty((MAX_BANDS, 6), np.int32)
    n = library()[0].measurements(
        plane.ctypes.data,
        *plane.shape[::-1],
        ink.ctypes.data,
        adjusted.ctypes.data,
        boxes.ctypes.data,
        MAX_BANDS,
        MAX_NORMALIZED,
    )
    if n <= 0:
        raise ValueError(
            {-2: "No visible line", -3: "Image band exceeds limit", -4: "Page too wide"}.get(
                n, "No valid sequence of lines"
            )
        )
    return Print(ink, boxes[:n], Image.fromarray(adjusted)), adjusted


def grids(page, adjusted):
    _plane(adjusted)
    geom = np.require(page.boxes, dtype=np.int32, requirements=["C", "A"])
    if geom.ndim != 2 or geom.shape[1] != 6 or len(geom) > MAX_BANDS:
        raise ValueError("Invalid geometry")
    widths = geom[:, 5].tolist()
    start = 0
    while start < len(widths):
        stride, end = 0, start
        while end < len(widths) and end - start < 64:
            width = max(stride, widths[end])
            if width * (end - start + 1) > 32768:
                break
            stride, end = width, end + 1
        if end == start or stride < 25:
            raise ValueError("Invalid band width")
        rows = geom[start:end]
        grid = np.zeros((end - start, 32, stride), np.uint8)
        fast = bind()[0].sample_bands(
            adjusted.ctypes.data,
            *adjusted.shape[::-1],
            rows.ctypes.data,
            len(rows),
            grid.ctypes.data,
            stride,
        )
        if not fast:
            # Unsupported scales and dimensions use the reference measurement.
            grid = next(Print(page.ink, rows, page.adjusted).batches())[1]
        yield start, grid, bool(fast)
        start = end


@dataclass(frozen=True)
class GrayField(Field):
    plane: np.ndarray

    def stream(self, i=0, j=None, *, proposed=False):
        if proposed:
            return super().stream(i, j, proposed=True)
        j = len(self) if j is None else j
        shapes = [(x - left, y - t) for left, t, x, y in self.region(i, j)]
        boxes = np.require(self.boxes[i:j], dtype=np.int32, requirements=["C", "A"])
        if boxes.shape != (j - i, 4):
            raise ValueError("Expected a bounded sequence of rectangles")
        _plane(self.plane)
        total = sum(w * h for w, h in shapes)
        if total > 2 * PIXELS or not all(size_ok(w, h) for w, h in shapes):
            raise ValueError("Excessive crop area")
        block = np.empty(total * 4, np.uint8)
        if not bind()[0].extract(
            self.plane.ctypes.data,
            *self.plane.shape[::-1],
            boxes.ctypes.data,
            len(boxes),
            block.ctypes.data,
            block.size,
        ):
            raise ValueError("Invalid crop region")
        cells = []
        a = 0
        for w, h in shapes:
            b = a + 4 * w * h
            cells.append(Glyph(w, h, block[a:b].tobytes()))
            a = b
        return Folio(tuple(cells))


def run_probabilities(classes, match):
    q, a = np.asarray(classes), np.asarray(match)
    if (
        q.ndim != 1
        or a.ndim != 2
        or len(q) != len(a)
        or q.dtype.kind not in "iu"
        or a.dtype.kind not in "fibu"
        or min(a.shape) < 1
        or sum(a.shape) > MAX_CELLS
        or int(q.max()) > np.iinfo(np.int32).max
        or int(q.min()) < -1
    ):
        raise ValueError("Invalid request within a 960-glyph reading window")
    q = np.require(q, dtype=np.int32, requirements=["C", "A"])
    a = np.require(a, dtype=np.float32, requirements=["C", "A"])
    out = np.zeros((sum(a.shape), CHANNELS), np.float32)
    if not bind()[0].sparse_runs(q.ctypes.data, *a.shape, a.ctypes.data, out.ctypes.data):
        raise ValueError("Invalid visual probabilities")
    return out


class FlowReader(AlphabetReader):
    """A serial reader. No page, question or previous answer is cached."""

    def __init__(self, model, *, capture=False, sparse=True):
        super().__init__(model, capture=capture)
        self.kernels_info = bind()[1]
        self.sparse = sparse

    def _located(self, plane):
        page, adjusted = bands(plane)
        regions = []
        fields = []
        for start, grid, _ in grids(page, adjusted):
            location, states = self.bands(grid)
            cuts = page.cuts(start, location.cpu().numpy())
            if len(cuts):
                pos = torch.as_tensor(cuts[:, :2].copy(), device=self.device, dtype=torch.long)
                fields.append(states[pos[:, 0], pos[:, 1]])
                regions.append(cuts[:, 2:])
        if not fields:
            raise ValueError("No detected centers")
        r = regions[0] if len(regions) == 1 else np.concatenate(regions)
        area = r[:, 3:5].astype("i8") - r[:, 1:3]
        if len(r) > MAX_OUTPUT or area.prod(1).sum() > 2 * PIXELS:
            raise ValueError("Excessive crop count or area")
        z = fields[0] if len(fields) == 1 else torch.cat(fields)
        return r[:, 1:].copy(), r[:, 0].astype(bool), z.float()

    @torch.inference_mode()
    def observe(self, question, source, *, controls=True):
        q = self.model.prepare(question).working.visual
        if not 1 <= len(q) < MAX_CELLS:
            raise ValueError("Use a nonempty question fitting within the reading window")
        im, plane, _ = unpack(source)
        boxes, gap, states = self._located(plane) if plane is not None else super()._centers(im)
        fits = len(q) + len(boxes) <= MAX_CELLS
        labels, query, keep, head = self._question(q)
        transfer, winner, mean = self._moments(
            states, torch.as_tensor(gap, device=self.device), query, keep, fits
        )
        selected = transfer[1].astype("i4")
        confidence = transfer[2].copy()
        confidence[gap] = 1
        args = (im, boxes, selected, confidence, self.register)
        field = Field(*args) if plane is None else GrayField(*args, plane)
        if not fits:
            return Observation(field, q, None, None, None, None, None, self.empty)
        soft = (run_probabilities if self.sparse else expected)(labels, transfer[3:])
        point = hard = None
        if controls:
            point = self.embeddings.index_select(0, winner)
            hard = expected(labels, labels[:, None] == transfer[0][None, :])
        return Observation(field, q, head, point, mean, hard, soft, self.empty)
