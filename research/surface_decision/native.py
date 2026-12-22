"""Run the two measured CPU implementations from their reviewed source."""

from ctypes import CDLL, c_int
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import subprocess

import numpy as np
from equisymbol.visual_dialogue.surface_decision import prepare, Choice

HERE = Path(__file__).resolve().parent
INPUT = (HERE / "compare.cc", HERE / "sweep.cc")
OPTIONS = ("-std=c++17", "-O3", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror")
COMPILER = "/usr/bin/g++"
F = np.ctypeslib.ndpointer


class Solver:
    def __init__(self):
        self.compiler = subprocess.check_output(
            [COMPILER, "--version"], text=True
        ).splitlines()[0]
        with TemporaryDirectory(prefix="read-surface-") as tmp:
            path = Path(tmp) / "decision.so"
            subprocess.run([COMPILER, *OPTIONS, *INPUT, "-o", path], check=True)
            self.digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.lib = CDLL(str(path))
        self.fast = self.lib.compare_sites
        self.sweep = self.lib.distribute
        boxes = F(dtype=np.int32, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
        self.fast.argtypes = [
            c_int,
            boxes,
            F(np.int64, 1, flags=("C", "ALIGNED")),
            F(np.int32, 1, flags=("C", "ALIGNED")),
            c_int,
            F(np.int64, 1, flags=("C", "ALIGNED", "WRITEABLE")),
        ]
        self.fast.restype = c_int
        self.sweep.argtypes = [
            c_int,
            c_int,
            boxes,
            F(np.int64, 2, flags=("C", "ALIGNED")),
            F(np.int64, 2, flags=("C", "ALIGNED", "WRITEABLE")),
        ]
        self.sweep.restype = c_int

    def compare(self, boxes, scores, full=False):
        m = prepare(boxes, scores)
        out = np.empty(4, np.int64)
        err = self.fast(len(m.order), m.boxes, m.weights, m.order, int(full), out)
        if err:
            raise ValueError(f"Native comparison returned {err}")
        return Choice(*map(int, out))

    def distribute(self, boxes, fields):
        """Independent scorer. Recompute every location mass. No caller-provided array lengths."""
        n = len(boxes)
        if not 0 < n <= 6400 or not 0 < len(fields) <= 8:
            raise ValueError("Use a nonempty grid with at most eight fields")
        # Recompute all masses in parallel, then resolve ties in raster order.
        b = np.asarray(boxes)
        if (
            b.shape != (n, 4)
            or b.dtype.kind not in "iu"
            or b.min() < 0
            or b.max() > 100_000_000
        ):
            raise ValueError("Invalid geometry in reference search")
        f = np.stack(list(fields), axis=1).astype(np.float64)
        if f.shape != (n, len(fields)) or not np.isfinite(f).all():
            raise ValueError("Invalid scores")
        with np.errstate(over="ignore", under="ignore"):
            # Use contiguous columns as in a stored single field, to fix ufunc rounding.
            cols = [np.exp(np.ascontiguousarray(v) - max(v)) for v in f.T]
        weights = np.ascontiguousarray(np.ldexp(np.array(cols).T, 48), dtype=np.int64)
        out = np.empty_like(weights)
        err = self.sweep(
            n,
            f.shape[1],
            np.require(b, dtype=np.int32, requirements="CA"),
            weights,
            out,
        )
        if err:
            raise ValueError(f"Native sweep returned {err}")
        return out, weights
