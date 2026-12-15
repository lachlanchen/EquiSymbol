"""Single-core repeated-run features and the corresponding optional ILM reader."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .. import stream_glance_cpu as cpu
from ..continuous_page import Reader
from .weights import read_file
from .workbench import ILM


SOURCE = cpu.HERE / "stream_budget_cpu.cpp"
FILE = cpu.ROOT / "models/glyph-stream/landmarks/budget.safetensors"
PIN = "ddce5abc5b2628be148dc3c3a9b6e76325555afab6149d24ac5b54e79ab414f9"
FEATURES = 110


@lru_cache(maxsize=1)
def library():
    """Keep the extension in its own library so ordinary readers are unaffected."""
    with TemporaryDirectory(prefix="ilm-budget-") as tmp:
        path = Path(tmp) / "reader.so"
        start = perf_counter()
        subprocess.run(
            ["g++", *cpu.FLAGS, str(SOURCE), str(cpu.SOURCES[1]), "-lmvec", "-lm", "-o", str(path)],
            check=True,
        )
        lib = cpu.Library(path, cpu.digest(path))
        lib.code.feature_map.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.c_int]
        lib.code.feature_map.restype = ct.c_int
        lib.compile_seconds = perf_counter() - start
        return lib


def features(ids, question_length):
    """Return features for a dense local indexing of the exact glyphs on a single page."""
    x = np.asarray(ids)
    n = x.size
    if (
        x.ndim != 1
        or not 2 <= n <= cpu.MAX
        or not isinstance(question_length, int)
        or isinstance(question_length, bool)
        or not 0 < question_length < n
        or x.dtype.kind not in "iu"
        or x.min() < 0
        or x.max() >= n
    ):
        raise ValueError("Supply 2 to 960 dense visual indices and a valid split")
    x = np.require(x, dtype=np.int32, requirements=["C", "A"])
    out = np.empty((n, FEATURES), np.float32)
    if not library().code.feature_map(x.ctypes.data, n, question_length, out.ctypes.data, out.size):
        raise ArithmeticError("Bad feature buffer")
    return out


class BudgetEye(cpu.Reader):
    """Keep the original rolling window interface and append the two trained maps."""

    def __init__(self, state, *, lib=None):
        raw = dict(state)
        maps = []
        for key, n in (("entry", 32), ("exit", 64)):
            x = raw.pop(f"extension.{key}.weight", None)
            if (
                x is None
                or x.shape != (n, FEATURES)
                or x.dtype != np.float32
                or not np.isfinite(x).all()
            ):
                raise ValueError("Missing or invalid landmark projection")
            maps.append(x.reshape(-1, 16, FEATURES).transpose(0, 2, 1).ravel())
        self.library = library() if lib is None else lib
        self.weights = np.concatenate([cpu.packed(raw), *maps])
        self.weights.setflags(write=False)
        if self.weights.size != self.library.code.dimensions():
            raise ValueError("Unexpected landmark packing")

    @classmethod
    def load(cls, pin=PIN, *, file=FILE, lib=None):
        return cls(read_file(file, pin), lib=lib)


def budget(*, layer=None, pen=None, predictor=None, press="trained", device="cpu"):
    """Share one unit of evidence across all repetitions of each matching run."""
    return ILM(
        reader=Reader(BudgetEye.load()),
        edition=PIN,
        layer=layer,
        pen=pen,
        predictor=predictor,
        press=press,
        device=device,
    )
