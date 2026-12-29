"""Queue reading before choosing the high-resolution seams of a photograph.

Each call gets its own page and prompt. No request, site or answer cache.
This is the unpadded FP32 path for separate visual fields. It also works
on CPU for checking exact geometry.
"""

from dataclasses import dataclass
import ctypes as C
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

import numpy as np
import torch
from . import printed_answer, camera_intervals, leaf, rapid_reading, parallel_ink
from .ink_span import camera
from .late_cuts import coordinates


@lru_cache(maxsize=1)
def kernel():
    """Use a private temporary build as in rapid_reading."""
    with TemporaryDirectory(prefix="eqg-photo-") as folder:
        lib = str(Path(folder, "original.so"))
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                lib,
            ],
            check=True,
            timeout=90,
        )
        f = C.CDLL(lib).photo_cuts
        p, i = C.c_void_p, C.c_int
        f.argtypes = [p, i, i, i, p, i, p]
        f.restype = i
        return f


class Ordinary(Exception):
    """A page outside the bounded workspaces uses the ordinary reader."""


def recut(image, positions):
    if not positions:
        return []
    if image.mode not in ("L", "RGB") or "transparency" in image.info:
        return camera_intervals.source_cuts(image, positions)
    pixels = np.require(np.asarray(image), dtype=np.uint8, requirements=["C", "A"])
    sites = np.require(positions, dtype=np.int32, requirements=["C", "A"])
    if sites.shape != (len(positions), 4) or len(positions) > 8192:
        raise ValueError("Invalid source rectangles")
    result = np.empty_like(sites)
    status = kernel()(
        pixels.ctypes.data,
        image.width,
        image.height,
        len(image.getbands()),
        sites.ctypes.data,
        len(sites),
        result.ctypes.data,
    )
    if status:
        return camera_intervals.source_cuts(image, positions)
    return result.tolist()


@dataclass
class Field:
    raw: np.ndarray
    valid: list
    vertical: list
    scale: list
    adaptive: bool

    @classmethod
    def make(cls, surface):
        g = camera.gray(surface.picture)
        if not surface.adaptive:
            stack = camera.line_array(g)
            if len(stack) > 32 or len(stack) * g.width > 384000 or g.width > 16384:
                raise Ordinary
            # Blank rows do not contribute vectors in camera.geometry.
            valid = [g.width if row else 0 for row in stack.any((1, 2))]
            return cls(stack, valid, [], [], False)
        rows = camera.auto_lines(g)
        if not rows or len(rows) > 32:
            raise Ordinary
        w = max(r.shape[1] for r, *_ in rows)
        if len(rows) * w > 384000 or w > 16384:
            raise Ordinary
        stack = np.zeros((len(rows), 32, w), np.uint8)
        valid, vertical, scale = [], [], []
        for j, (r, t, b, f) in enumerate(rows):
            stack[j, :, : r.shape[1]] = r
            valid.append(r.shape[1] if r.any() else 0)
            vertical.append((t, b))
            scale.append(f)
        return cls(stack, valid, vertical, scale, True)

    def boxes(self, original, sites):
        clean = rapid_reading.rectangles(self.raw, sites)
        if not self.adaptive:
            return clean
        wide = original.width
        projected = []
        for x, y, r, _ in clean:
            j = y // 32
            t, b = self.vertical[j]
            ratio = self.scale[j]
            a = min(wide - 1, round(x * ratio))
            z = min(wide, max(a + 1, round(r * ratio)))
            projected.append((a, t, z, b))
        return recut(original, projected)


class Camera:
    """Serial access to two temporary buffers on the device of the supplied desk."""

    def __init__(self, desk):
        self.desk = desk
        model = desk.adaptive
        if (
            model is None
            or model.optical is not desk.reader.model.optical
            or model.language is not desk.reader.model.language
        ):
            raise ValueError("The desk must retain original source coordinates")
        self.device = model.language.directions.device
        self.lock = Lock()
        self.gpu = self.device.type == "cuda"
        self.locations = torch.empty(
            (2, 8192, 3), dtype=torch.long, pin_memory=self.gpu
        )
        kernel()
        rapid_reading.kernels()

    def sites(self, field, counter):
        eye = self.desk.adaptive.optical.eye
        grid, points = eye(torch.from_numpy(field.raw).to(self.device))
        live = grid[..., 0] >= 0
        # Widths are integral multiples of four. Even phase three in the last
        # covered receptive field is valid, and phase zero beyond it never is.
        if min(field.valid) < field.raw.shape[-1]:
            last = torch.as_tensor(field.valid, device=self.device)
            cols = torch.arange(grid.size(1), device=self.device) * 4
            live = live & (cols[None] < last[:, None])
        index = torch.where(live)
        n = len(index[0])
        if n < 1 or n > 8192:
            raise Ordinary
        here = self.locations[counter, :n]
        here.copy_(coordinates(grid, index), non_blocking=True)
        return here, points[index]

    def project(self, points):
        model = self.desk.adaptive
        return torch.cat(
            [
                model.optical.eye.read(row) @ model.language.directions
                for row in points.split(512)
            ]
        )

    @torch.inference_mode()
    def read(self, encoded, question):
        with self.lock:
            start = perf_counter()
            try:
                return self._read(encoded, question, start), True
            except Ordinary:
                out = printed_answer.extract(self.desk, encoded, question)
                return out, False

    def _read(self, encoded, question, start):
        page = leaf.surface(leaf.photo(encoded), True)
        ask = leaf.surface(question, True)
        framed = perf_counter()
        first = Field.make(page)
        second = Field.make(ask)
        pi, pv = self.sites(first, 0)
        qi, qv = self.sites(second, 1)
        if len(qi) > 128:
            raise Ordinary
        if self.gpu:
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(self.device))
        queued = parallel_ink.enqueue(
            self.desk.adaptive.language, self.project(pv), self.project(qv)
        )
        if self.gpu:
            ready.synchronize()
        p = first.boxes(page.picture, pi.numpy())
        q = second.boxes(ask.picture, qi.numpy())
        bounds = parallel_ink.finish(queued)
        if self.gpu:
            torch.cuda.synchronize(self.device)
        decided = perf_counter()
        answer = rapid_reading.render(page.picture, p, q, None, bounds)
        chosen = p[slice(*answer.span)]
        leaf.check_answer(page.picture, chosen, answer.png, answer.eqg, answer.places)
        end = perf_counter()
        return printed_answer.Reading(
            answer,
            chosen,
            (page.adaptive, ask.adaptive),
            framed - start,
            decided - framed,
            end - decided,
        )
