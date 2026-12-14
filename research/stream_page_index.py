"""Direct access to individual glyph windows within the verified training archives."""

from __future__ import annotations

import ctypes as ct
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from radial.stream_codec import START, END, LIMIT
from research.stream_legend import sha

FILE = Path(__file__).with_suffix(".cpp")
EDGE = 0x110000
PAD = EDGE + 1
WINDOW = 768
PRIVATE = Path(".local/stream-v1/page-encoder")
PUBLIC = Path("evidence/stream-v1/page-encoder")


def native():
    with TemporaryDirectory(prefix="read-glyphs-") as tmp:
        dest = Path(tmp) / "index.so"
        command = ["g++", "-std=c++17", "-O3", "-fPIC", "-shared", str(FILE), "-o", str(dest)]
        subprocess.run(command, check=True)
        binary = sha(dest)
        lib = ct.CDLL(str(dest))
    vec, k = ct.c_void_p, ct.c_uint32
    lib.locate.argtypes = [vec, k, k, vec, k, k, k, k, vec, k, vec]
    lib.locate.restype = ct.c_longlong
    lib.gather_pages.argtypes = [vec, k, k, vec, vec, k, vec, k, k, vec]
    lib.gather_pages.restype = ct.c_int
    return lib, binary


def array(x, dtype):
    if (
        not isinstance(x, np.ndarray)
        or x.dtype != dtype
        or x.ndim != 1
        or not x.flags.c_contiguous
        or not 0 < len(x) < 2**32
    ):
        raise ValueError("Use one nonempty contiguous array")
    return x


class Index:
    def __init__(self, codec, sources, width=WINDOW):
        if (START, END) != (LIMIT + 1, LIMIT) or not 1 <= width < 65536 or not sources:
            raise ValueError("Wrong physical stream format")
        stride = max(map(len, codec.vocabulary)) + 1
        if stride > 256 or len(codec.vocabulary) != LIMIT:
            raise ValueError("Unexpected vocabulary")
        slab = bytearray(stride * LIMIT)
        for k, value in enumerate(codec.vocabulary):
            if not value:
                raise ValueError("Empty symbol in archive")
            i = k * stride
            slab[i] = len(value)
            slab[i + 1 : i + 1 + len(value)] = value
        self.width = width
        self.table = np.frombuffer(slab, dtype=np.uint8)
        self.header = (self.table.ctypes.data, LIMIT, stride)
        self.inputs = tuple(array(x, "<u2") for x in sources)
        self.pointers = np.array([x.ctypes.data for x in self.inputs], np.uintp)
        self.sizes = np.array([len(x) for x in self.inputs], "<u4")
        self.fn, self.binary = native()

    def enumerate(self, idx, gaps=()):
        pool = self.inputs[idx]
        freq = np.zeros(EDGE + 1, np.uint64)
        first = 0
        locations = []
        for end, n in [*gaps, (len(pool), 0)]:
            if first > end or n < 0 or n + end > len(pool) or (n == 0 and end < len(pool)):
                raise ValueError("Invalid exclusions")
            if end > first:
                count = end - first
                # At worst an all-ASCII piece contributes one scalar per byte.
                capacity = 1 + count * (self.header[-1] - 1) // self.width
                if capacity >= 2**32:
                    raise ValueError("Split a large source segment")
                loc = np.empty(capacity, np.uint64)
                m = self.fn.locate(
                    *self.header,
                    pool.ctypes.data,
                    len(pool),
                    first,
                    end,
                    self.width,
                    loc.ctypes.data,
                    capacity,
                    freq.ctypes.data,
                )
                if m < 0:
                    raise ValueError(f"Invalid corpus encoding at segment {first}..{end} ({m})")
                locations.append(loc[:m].copy())
            first = end + n
        if not locations:
            raise ValueError("No retained pages")
        addresses = np.concatenate(locations)
        if (addresses >> 40).sum() != freq.sum():
            raise ArithmeticError("Position accounting failed")
        return addresses, freq

    def get(self, request, dest=None):
        req = np.asarray(request)
        if req.dtype != np.uint64 or req.ndim != 2 or req.shape[1] != 2 or not 1 <= len(req) <= 32768:
            raise ValueError("Expect source file and page address")
        req = np.ascontiguousarray(req)
        shape = (len(req), self.width)
        if dest is None:
            dest = np.empty(shape, dtype=np.int32)
        if (
            dest.shape != shape
            or dest.dtype != np.int32
            or not dest.flags.c_contiguous
            or not dest.flags.writeable
        ):
            raise ValueError("Require writable int32 destination")
        if np.shares_memory(req, dest) or any(np.shares_memory(x, dest) for x in self.inputs):
            raise ValueError("Overlapping source and destination")
        code = self.fn.gather_pages(
            *self.header,
            self.pointers.ctypes.data,
            self.sizes.ctypes.data,
            len(self.inputs),
            req.ctypes.data,
            len(req),
            self.width,
            dest.ctypes.data,
        )
        if code:
            raise ValueError(f"Invalid page address ({code})")
        return dest
