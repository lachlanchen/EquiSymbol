"""Optional CPU implementation for the editable Walsh field.

Uses a private, temporary library compiled once per process. The default
grid is unchanged. No decoded guess, category filter or approximate
transform is used. Inference only.
"""

from __future__ import annotations
import ctypes as c
import functools
import math
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path
import torch
from torch.nn import functional as F
from .stream_brush_field import Deferred
from .stream_packed_brush import PackedGrid, signature, SCALE, FULL, BLOCKS, WORDS, D
from .stream_shared_brush import SharedGrid

SOURCE = Path(__file__).with_name("stream_field_cpu.c")
FLAGS = ("-O3", "-std=c11", "-fPIC", "-shared", "-fno-fast-math", "-ffp-contract=off", "-march=native")


@functools.lru_cache(maxsize=1)
def compiled():
    src = SOURCE.read_bytes()
    with tempfile.TemporaryDirectory(prefix="equisymbol-field-") as d:
        target = Path(d) / "cpu.so"
        subprocess.run(
            ["/usr/bin/cc", *FLAGS, "-x", "c", "-", "-o", str(target)],
            input=src,
            cwd=d,
            check=True,
            capture_output=True,
        )
        lib = c.CDLL(str(target))
        lib.eq_transform.argtypes = [c.c_size_t, c.c_size_t, c.c_double, c.c_void_p]
        lib.eq_add.argtypes = [c.c_size_t] * 3 + [c.c_void_p] * 3
        lib.eq_transform.restype = lib.eq_add.restype = c.c_int
        return lib, dict(
            source=sha256(src).hexdigest(),
            binary=sha256(target.read_bytes()).hexdigest(),
            binary_bytes=target.stat().st_size,
            compiler=subprocess.check_output(["/usr/bin/cc", "-dumpfullversion"], text=True).strip(),
            flags=list(FLAGS),
        )


def _regular(x, dtype):
    # ctypes cannot interpret subclasses, lazy negation, masked or sparse storage.
    return (
        type(x) is torch.Tensor
        and x.device.type == "cpu"
        and x.dtype == dtype
        and x.layout == torch.strided
        and not x.is_neg()
        and not x.is_conj()
        and not x.requires_grad
    )


def transform(x, width=None):
    if not _regular(x, torch.float64) or x.ndim != 2 or not 0 < len(x) <= 128:
        raise ValueError("expected a real CPU matrix")
    n = x.size(1) if width is None else width
    if (
        not isinstance(n, int)
        or isinstance(n, bool)
        or n > 2**20
        or not 0 < x.size(1) <= n
        or n & (n - 1)
    ):
        raise ValueError("bad carrier extent")
    y = x.new_zeros((len(x), n))
    y[:, : x.size(1)].copy_(x)
    if compiled()[0].eq_transform(len(x), n, 1 / math.sqrt(n), y.data_ptr()):
        raise ValueError("invalid field or overflow")
    return y


def add(dots, address):
    if not _regular(dots, torch.float64) or not _regular(address, torch.uint8):
        raise ValueError("expected CPU scores and one-byte addresses")
    if dots.ndim != 3 or address.ndim != 2 or dots.size(1) != 256 or dots.size(0) != address.size(1):
        raise ValueError("invalid lookup tensors")
    k, _, n = dots.shape
    m = len(address)
    if not (0 < n <= 128 and 0 < m <= 65536 and 0 < k <= 64):
        raise ValueError("lookup bounds")
    dots = dots.contiguous()
    if dots.data_ptr() % 8:
        dots = dots.clone()
    address = address.contiguous()
    out = dots.new_empty((n, m))
    if compiled()[0].eq_add(n, m, k, dots.data_ptr(), address.data_ptr(), out.data_ptr()):
        raise ValueError("invalid lookup")
    return out


class FastField:
    def __init__(self, grid):
        if type(grid) not in (Deferred, PackedGrid, SharedGrid):
            raise ValueError("unsupported camera")
        self.carrier, self.count = grid.carrier, grid.count
        self.original = grid
        self.code = grid.code
        if type(grid) is Deferred:
            self.table = grid.table

    @torch.no_grad()
    def linear(self, z):
        if z.ndim != 2 or not 0 < len(z) <= 128 or not torch.isfinite(z).all():
            raise ValueError("expected 1 to 128 visual features")
        old = self.original
        v = F.normalize(z.detach().cpu().double(), dim=1)
        if type(old) is Deferred:
            if z.shape[1] != old.table.shape[1]:
                raise ValueError("wrong embedding width")
            return SCALE * F.linear(v, old.table)
        if z.size(1) != FULL or signature(old.model) != old.version:
            raise ValueError("model changed or invalid embedding")
        atoms = old.model.atoms.double()
        if type(old) is SharedGrid:
            atoms = atoms.index_select(0, old.model._order)
        vectors = atoms.reshape(-1, BLOCKS, WORDS, D)
        dots = torch.einsum("nbd,kbwd->kbnw", v.reshape(-1, BLOCKS, D), vectors).reshape(
            -1, len(z), WORDS
        )
        raw = add(dots.transpose(1, 2), old.model.names)
        return raw.mul_(old.inverse).mul_(SCALE)

    @torch.no_grad()
    def scores(self, z, edit=None):
        field = transform(self.linear(z), self.carrier.extent)
        if edit is not None:
            field = edit(field)
        if not _regular(field, torch.float64) or field.shape != (len(z), self.carrier.extent):
            raise ValueError("invalid activation")
        return transform(field)[:, : self.count].contiguous(), field
