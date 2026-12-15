"""Context on both sides of a possible gap, measured before assigning names."""

from __future__ import annotations
from functools import lru_cache
import ctypes
import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from .stream_glance import Selector
from .stream_image_pointer import Page

DESIGN = "cf3b41bcf8a1fa6f7fd310d4a62cd65c0f637e78a6eb46f1c0a0878fb338ade4"
ARMS = ("unrestricted", "ordered")
DIAGONALS = (0, 2, 8)
SIZE = 15
COLS = 21
SOURCE = Path(__file__).with_suffix(".cpp")


@lru_cache(maxsize=1)
def compiled():
    with TemporaryDirectory(prefix="anchors-") as d:
        out = Path(d) / "measure.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                str(SOURCE),
                "-o",
                str(out),
            ],
            check=True,
        )
        digest = hashlib.sha256(out.read_bytes()).hexdigest()
        run = ctypes.CDLL(str(out)).anchors
        run.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        run.restype = ctypes.c_int
        size = out.stat().st_size
    return run, digest, size


def field(keys, m):
    """Integer maxima. The question has m cells and the page follows it."""
    x = np.asarray(keys)
    if (
        x.ndim != 1
        or x.dtype.kind not in "iu"
        or not isinstance(m, (int, np.integer))
        or not 0 < int(m) < len(x) <= 960
        or int(x.min()) < 0
        or int(x.max()) >= 2**31
    ):
        raise ValueError("Input must be a nonnegative key vector for the joint page")
    x = np.ascontiguousarray(x, dtype="i4")
    m = int(m)
    out = np.empty((len(x) - m, len(DIAGONALS), 7), "u2")
    if compiled()[0](x.ctypes.data, m, len(x) - m, out.ctypes.data) != 1:
        raise ValueError("Bad field sizes")
    return out


def encode(v):
    a = v.astype("i4")
    return ((510 * a + (32 + a)) // (2 * (32 + a))).astype("u1")


def columns(method):
    if method not in ARMS:
        raise ValueError(method)
    suffix = (3, 4) if method == "ordered" else (5, 6)
    return tuple(7 * i + j for i in range(3) for j in (0, 1, 2, *suffix))


def measures(keys, m, method=None):
    raw = encode(field(keys, m)).reshape(len(keys) - int(m), COLS)
    return raw if method is None else raw[:, columns(method)]


def lift(page, method):
    # Standalone calls calculate on original physical addresses. Training
    # precomputes the exact same 15 byte columns on authenticated input only.
    if page.attention is not None or page.layout.size(-1) != 18:
        raise ValueError("Expected raw visual layout")
    x = page.source.detach().cpu().numpy()
    a = np.zeros((*x.shape, SIZE), "u1")
    for k, (m, n) in enumerate(page.sizes.tolist()):
        if not 0 < n <= 960:
            raise ValueError("Empty page")
        if m + n > x.shape[1]:
            raise ValueError("Truncated visual input")
        a[k, m : m + n] = measures(x[k, : m + n], m, method)
    return torch.as_tensor(a, device=page.layout.device)


class Projection(nn.Linear):
    def __init__(self, method):
        if method not in ARMS:
            raise ValueError(method)
        with torch.random.fork_rng(devices=[]):
            super().__init__(15, 18, bias=False)
            nn.init.zeros_(self.weight)
        self.method = method


class Anchored(Selector):
    def __init__(self, method):
        super().__init__("shift")
        self.extension = Projection(method)

    def states(self, page, bank):
        if page.layout.size(-1) == 18:
            extra = lift(page, self.extension.method)
            raw = page.layout
        else:
            if not self.training or page.layout.size(-1) != 33:
                raise ValueError("Inference always recomputes matches")
            raw, extra = page.layout.split([18, 15], -1)
        # Keep the original byte scale. Selector applies its usual /255
        # normalization, so the initialized model is exactly the parent.
        values = raw.float() + self.extension(extra.float()).float()
        return super().states(Page(page.source, values, page.attention, page.sizes), bank)
