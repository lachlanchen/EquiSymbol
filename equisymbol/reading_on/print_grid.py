"""Locate intact 32-pixel printing with an unknown phase, margins and line breaks.

The only vocabulary is a table of binary images. Retain all original pixels
at accepted addresses. If the visual evidence is ambiguous, let the ordinary
scanner read the whole field rather than splice two incompatible layouts.
"""

from collections import defaultdict
from ctypes import CDLL, c_int
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from numpy.ctypeslib import ndpointer
from PIL import Image

CPP = Path(__file__).with_suffix(".cpp")
DIGEST = "65e38fa2244c4a4b2f069705889a88096aa48133a94d330c4cf68c6ab7ac289a"
SIDE = 32
MAX_MARKS = 508
MAX_HITS = 65536


@lru_cache(maxsize=1)
def engine():
    code = CPP.read_bytes()
    if sha256(code).hexdigest() != DIGEST:
        raise RuntimeError("Unverified registration source")
    with TemporaryDirectory(prefix="print-grid-") as name:
        home = Path(name).resolve()
        lib = home / "windows.so"
        subprocess.run(
            [
                "/usr/bin/c++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-O3",
                "-fPIC",
                "-shared",
                "-x",
                "c++",
                "-",
                "-o",
                str(lib),
            ],
            cwd=home,
            env={"PATH": "/usr/bin:/bin", "LANG": "C", "TMPDIR": str(home)},
            input=code,
            check=True,
            timeout=40,
        )
        routine = CDLL(str(lib)).printed_windows
    table = ndpointer(dtype=np.uint8, ndim=2, flags="C_CONTIGUOUS")
    indices = ndpointer(dtype=np.int32, ndim=2, flags=("C_CONTIGUOUS", "WRITEABLE"))
    routine.argtypes = [table, c_int, c_int, table, c_int, indices, c_int]
    routine.restype = c_int
    return routine


def silhouette(picture):
    if not isinstance(picture, Image.Image) or not (
        1 <= min(picture.size)
        and max(picture.size) <= 8192
        and picture.width * picture.height <= 8000000
    ):
        raise ValueError("Use one field of up to eight megapixels")
    # Composite transparent drawings on paper before measuring visible ink.
    if "A" in picture.getbands() or "transparency" in picture.info:
        base = Image.new("RGBA", picture.size, "white")
        base.alpha_composite(picture.convert("RGBA"))
        picture = base
    return np.ascontiguousarray(np.asarray(picture.convert("L")) < 128, dtype=np.uint8)


def find(mask, bank):
    if (
        mask.ndim != 2
        or mask.dtype != np.uint8
        or mask.size > 8000000
        or not mask.size
        or mask.max() > 1
    ):
        raise ValueError("Expected a binary image")
    if (
        bank.ndim != 2
        or bank.dtype != np.uint8
        or bank.shape[1] != 128
        or not 1 <= len(bank) <= 65536
    ):
        raise ValueError("Expected a nonempty table of 32-pixel silhouettes")
    hits = np.empty((MAX_HITS, 3), np.int32)
    n = engine()(
        np.ascontiguousarray(mask),
        *mask.shape,
        np.ascontiguousarray(bank),
        len(bank),
        hits,
        len(hits),
    )
    return hits[:n].copy() if n >= 0 else None


@dataclass(frozen=True)
class Plan:
    pixels: int
    tops: tuple[int, ...]
    tied: bool = False


def better(a, b):
    if a is None or (b is not None and b.pixels > a.pixels):
        return b
    if b is not None and a.pixels == b.pixels:
        return Plan(a.pixels, a.tops, True)
    return a


def lines(ink, scores):
    """Maximize matched mass over all disjoint complete row covers.

    At a boundary, a next line has to contain the first uncovered
    foreground row. Any skipped row is all white. There are at most
    32 possible starts and no reward for extra margins.
    """
    height = len(ink)
    after = np.minimum.accumulate(np.where(ink, np.arange(height), height)[::-1])[::-1]

    @lru_cache(None)
    def solve(boundary):
        if boundary == height or int(after[boundary]) == height:
            return Plan(0, ())
        first = int(after[boundary])
        best = None
        for y in range(max(boundary, first - SIDE + 1), min(height - SIDE, first) + 1):
            mass = scores.get(y)
            if mass:
                tail = solve(y + SIDE)
                if tail is not None:
                    best = better(
                        best, Plan(mass + tail.pixels, (y, *tail.tops), tail.tied)
                    )
        return best

    try:
        return solve(0)
    finally:
        solve.cache_clear()


@dataclass(frozen=True)
class Location:
    status: str
    boxes: tuple
    foreground: int
    matched: int
    rows: tuple
    phase: int | None

    def report(self):
        return dict(
            status=self.status,
            cells=len(self.boxes),
            foreground=self.foreground,
            matched=self.matched,
            rows=list(self.rows),
            phase=self.phase,
        )


class Grid:
    """One optical table shared by every page. No question or answer state."""

    def __init__(self, bank):
        if (
            not isinstance(bank, np.ndarray)
            or bank.dtype != np.uint8
            or bank.ndim != 2
            or bank.shape[1] != 128
            or not 1 <= len(bank) <= 65536
        ):
            raise ValueError("Expected an image bank")
        if len({bytes(row) for row in bank}) != len(bank):
            raise ValueError("Use a bank with unique tiles")
        self.table = bank.copy(order="C")
        self.table.setflags(write=False)
        self.counts = np.unpackbits(bank, axis=1).sum(axis=1).tolist()

    def locate(self, picture):
        surface = silhouette(picture)
        totals = surface.sum(axis=1)
        active = int(totals.sum())

        def refuse(reason, best=0):
            return Location(reason, (), active, best, (), None)

        if active == 0:
            return refuse("blank")
        if min(surface.shape) < SIDE:
            return refuse("small")
        hits = find(surface, self.table)
        if hits is None:
            return refuse("excess")
        if not len(hits):
            return refuse("unregistered")
        weights = defaultdict(lambda: defaultdict(int))
        for y, x, k in hits.tolist():
            weights[x % SIDE][y] += self.counts[k]
        cols = np.flatnonzero(surface.any(axis=0))
        lo, hi = int(cols[0]), int(cols[-1])
        best = chosen = None
        for phase, scores in sorted(weights.items()):
            # A clipped cell cannot be returned as a complete stream.
            start = lo - (lo - phase) % SIDE
            width = (hi - start) // SIDE + 1
            if start < 0 or start + SIDE * width > picture.width:
                continue
            path = lines(totals > 0, scores)
            if path is not None:
                if best is None or path.pixels > best.pixels:
                    chosen = start, width
                best = better(best, path)
        if best is None:
            return refuse("incomplete")
        if best.tied:
            return refuse("ambiguous", best.pixels)
        if best.pixels > active:
            raise ArithmeticError("Overlapping hits")
        if 5 * best.pixels < 4 * active:
            return refuse("unsupported", best.pixels)
        x0, count = chosen
        top = best.tops[-1]
        last = int(np.flatnonzero(surface[top : top + SIDE].any(axis=0))[-1])
        final = (last - x0) // SIDE + 1
        n = (len(best.tops) - 1) * count + final
        if n > MAX_MARKS:
            return refuse("long", best.pixels)
        boxes = tuple(
            (x0 + SIDE * j, y, x0 + SIDE * (j + 1), y + SIDE)
            for y in best.tops
            for j in range(final if y == top else count)
        )
        if (
            not n
            or n != len(boxes)
            or sum(int(surface[y:Y, x:X].sum()) for x, y, X, Y in boxes) != active
        ):
            raise ArithmeticError("The recovered stream dropped ink")
        return Location("ready", boxes, active, best.pixels, best.tops, x0 % SIDE)
