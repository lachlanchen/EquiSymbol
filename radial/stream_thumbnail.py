"""Shape-only input before a reading. No character table or learned camera."""

from __future__ import annotations

from collections import defaultdict
import ctypes as ct
from functools import lru_cache
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .stream_atlas import luminance
from .stream_folio import Glyph
from .stream_reading_pixels import coarse, ink
from .stream_typebank import rectangle


def slow(cell):
    """Reference field. Omit the central view entirely."""
    field = ink(luminance(cell)).astype("f") / 255
    return coarse(rectangle(field, False)[None])[0].reshape(-1)


@lru_cache(maxsize=1)
def native():
    source = Path(__file__).with_suffix(".cpp")
    with TemporaryDirectory(prefix="glance-") as tmp:
        dest = Path(tmp) / "thumbnail.so"
        flags = ["-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared"]
        subprocess.run(["g++", *flags, str(source), "-o", str(dest)], check=True)
        lib = ct.CDLL(str(dest))
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    for method in [lib.prepare, lib.pool]:
        method.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p]
        method.restype = ct.c_int
    return lib, digest


class Thumbnail:
    def __init__(self, *, compiled=None):
        self.code = self.digest = None
        if compiled is not False:
            try:
                self.code, self.digest = native()
            except (OSError, subprocess.CalledProcessError):
                if compiled:
                    raise

    def group(self, raw, width, height, count):
        """Check every native buffer length at the Python boundary."""
        if (
            not isinstance(raw, bytes)
            or any(isinstance(x, bool) or not isinstance(x, int) for x in (width, height, count))
            or not 1 <= width <= 128
            or not 1 <= height <= 128
            or not 1 <= count <= 1024
            or len(raw) != 4 * width * height * count
            or self.code is None
        ):
            raise ValueError("Invalid block of small input images")
        normalized = np.empty((count, height, width), "f")
        if not self.code.prepare(raw, count, width, height, normalized.ctypes.data):
            raise ArithmeticError("Unsupported rounding mode or invalid input")
        side = max(height, width)
        a, b = max(1, round(40 * width / side)), max(1, round(40 * height / side))
        resized = np.empty((count, b, a), "f")
        method = cv2.INTER_AREA if side > 40 else cv2.INTER_LINEAR
        for picture, output in zip(normalized, resized, strict=True):
            converted = cv2.resize(picture, (a, b), dst=output, interpolation=method)
            if converted is not output:
                output[:] = converted
        result = np.empty((count, 256), np.uint8)
        if not self.code.pool(resized.ctypes.data, count, a, b, result.ctypes.data):
            raise ArithmeticError("Unsupported rounding mode or invalid footprint")
        return result

    def __call__(self, cells):
        cells = tuple(cells)
        if not 0 < len(cells) <= 32768:
            raise ValueError("Empty or oversized set of pictures")
        out = np.empty((len(cells), 256), "u1")
        groups = defaultdict(list)
        for i, g in enumerate(cells):
            if not isinstance(g, Glyph):
                raise TypeError("Expected physical cells")
            if self.code is None or max(g.width, g.height) > 128:
                out[i] = slow(g)
            else:
                groups[g.width, g.height].append(i)
        for (w, h), indices in groups.items():
            step = min(1024, 1048576 // (w * h))
            for start in range(0, len(indices), step):
                slots = indices[start : start + step]
                raw = b"".join(cells[i].rgba for i in slots)
                out[slots] = self.group(raw, w, h, len(slots))
        return out
