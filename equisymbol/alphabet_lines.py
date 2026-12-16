"""Measure all ink bands together. Retain the original Pillow resampling rule."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
from PIL import Image

from .lines import MAX_BANDS, MAX_NORMALIZED
from .visual_runs import kernels


@lru_cache(maxsize=1)
def library():
    path = Path(__file__).with_suffix(".cpp")
    with TemporaryDirectory(prefix="equisymbol-lines-") as root:
        out = Path(root) / "lines.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-march=native",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fPIC",
                "-shared",
                str(path),
                "-o",
                str(out),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(out))
        p, i = ctypes.c_void_p, ctypes.c_int
        lib.measurements.argtypes = [p, i, i, p, p, p, i, i]
        lib.measurements.restype = i
        return lib, dict(
            source=sha256(path.read_bytes()).hexdigest(),
            executable=sha256(out.read_bytes()).hexdigest(),
            bytes=out.stat().st_size,
        )


class Print(NamedTuple):
    ink: np.ndarray
    boxes: np.ndarray
    adjusted: Image.Image

    def batches(self):
        """Pack unchanged height-32 bands without padding each line separately."""
        rows = self.boxes.tolist()
        a = 0
        while a < len(rows):
            b, stride = a, 0
            while b < len(rows) and b - a < 64:
                k = max(stride, rows[b][-1])
                if k * (b - a + 1) > 32768:
                    break
                b, stride = b + 1, k
            if a == b:
                raise ValueError("Image band exceeds limit")
            grid = np.zeros((b - a, 32, stride), dtype=np.uint8)
            for i in range(a, b):
                x, y, r, s, n, _ = rows[i]
                line = self.adjusted.crop((x, y, r, s))
                pixels = line.resize((n, 26), Image.Resampling.BILINEAR).tobytes()
                grid[i - a, 3:29, 12 : 12 + n] = np.frombuffer(pixels, np.uint8).reshape(26, n)
            yield a, grid
            a = b

    def cuts(self, start, location):
        """Same native cut rule as the dense reader, with the measured integer widths."""
        a = np.require(location, dtype=np.float32, requirements=["C", "A"])
        if (
            not isinstance(self.boxes, np.ndarray)
            or self.boxes.ndim != 2
            or self.boxes.shape[1] != 6
            or self.boxes.dtype != np.int32
            or not self.boxes.flags.c_contiguous
            or not isinstance(self.ink, np.ndarray)
            or self.ink.dtype != np.uint8
            or self.ink.ndim != 2
            or not self.ink.flags.c_contiguous
            or a.ndim != 3
            or a.shape[2] != 4
            or len(a) < 1
            or start < 0
            or start + len(a) > len(self.boxes)
            or not 0 < a.shape[1] <= 16384
        ):
            raise ValueError("Invalid camera alignment")
        boxes = self.boxes[start : start + len(a)]
        out = np.empty((min(len(a) * a.shape[1], 32768), 7), dtype=np.int32)
        count = kernels()[0].find_cuts(
            a.ctypes.data,
            *a.shape[:2],
            boxes.ctypes.data,
            self.ink.ctypes.data,
            self.ink.shape[1],
            self.ink.shape[0],
            out.ctypes.data,
            len(out),
        )
        if count < 0:
            raise ValueError("Invalid or excessive line detections")
        return out[:count]


def measure(im):
    if (
        not isinstance(im, Image.Image)
        or im.mode != "L"
        or min(im.size) < 1
        or max(im.size) > 32768
        or im.width * im.height > 32000000
    ):
        raise ValueError("Expected a bounded grayscale page")
    a = np.asarray(im)
    ink = np.empty_like(a)
    adjusted = np.zeros_like(a)
    rows = np.empty((MAX_BANDS, 6), dtype=np.int32)
    count = library()[0].measurements(
        a.ctypes.data,
        *im.size,
        ink.ctypes.data,
        adjusted.ctypes.data,
        rows.ctypes.data,
        MAX_BANDS,
        MAX_NORMALIZED,
    )
    if count <= 0:
        raise ValueError(
            {-2: "No visible line", -3: "Image band exceeds limit", -4: "Page too wide"}.get(
                count, "No valid sequence of lines"
            )
        )
    return Print(ink, rows[:count], Image.fromarray(adjusted))
