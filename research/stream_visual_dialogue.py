"""A coordinate index into strict, unmodified storage. Roles occupy separate cells."""

from pathlib import Path
import ctypes as ct
from tempfile import TemporaryDirectory
import subprocess
import numpy as np

from radial import stream_codec as codes
from research import stream_episodes as original
from research.stream_legend import read, sha, ASSETS
from research.stream_page_index import EDGE as END, PUBLIC as PAGE, PRIVATE

PUBLIC = PAGE / "writing"
HERE = PRIVATE / "writing"
SOURCE = "cb75a8d640afd143a96e5316396815f6c60e1992ed434d0e2e8031bb373da91b"
METHOD = PUBLIC / "corpus.md"
RULE = "db8ac1028dd9b725e57e5fc9c10693cf0d84da584f3e4ecef1e869de7c616c30"
ROWS = PUBLIC / "index.json"
SOURCE_CODE = Path("research/stream_visual_dialogue.cpp")
TYPED = PRIVATE / "source/typed.safetensors"
ORIGINAL = "d9a39ba521baf52854ca9e083bfa7572d65e8a3d870ea8e1f01aebf15f0f251d"
ITEM = np.dtype(
    [("row", "<u4"), ("where", "<u4"), ("n", "<u2"), ("s", "<u2"), ("t", "<u2"), ("kind", "<u2")]
)
FIELDS = ("turns", "supervised", "loss", "retained", "lookups", "terminal_lookups", "cells")
PAD = END + 15


def compiler():
    with TemporaryDirectory(prefix="eq-lesson-") as temp:
        f = Path(temp) / "read.so"
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-fPIC", "-shared", str(SOURCE_CODE), "-o", str(f)], check=True
        )
        lib = ct.CDLL(str(f))
        binary = sha(f)
    v, k = ct.c_void_p, ct.c_uint32
    lib.dialogue_index.argtypes = [v, k, v, k, v, k, v, k, v, v]
    lib.dialogue_index.restype = ct.c_longlong
    lib.dialogue_gather.argtypes = [v, k, v, k, v, k, k, k, v, v]
    lib.dialogue_gather.restype = ct.c_int
    return lib, binary


def array(x, dtype, rank=1):
    if (
        not isinstance(x, np.ndarray)
        or x.ndim != rank
        or not 0 < len(x) < 2**32
        or x.dtype != dtype
        or not x.flags.c_contiguous
        or not x.flags.aligned
    ):
        raise ValueError("Wrong storage layout")
    return x.ctypes.data


def strict():
    if not __debug__ or sha(METHOD) != RULE or sha(original.RELEASE) != SOURCE or sha(TYPED) != ORIGINAL:
        raise ValueError("Bind the retained assistant archive and visual observations")
    manifest = read(original.RELEASE)
    _, sources, alphabet = original.metadata()
    if manifest["sources"] != sources or manifest["alphabet"] != alphabet:
        raise ValueError("Altered dialogue sources")
    return manifest


class Archive:
    def __init__(self, codec=None):
        self.codec = codec or codes.StreamCodec.load(ASSETS / "bytes.json")
        pieces = self.codec.vocabulary
        self.stride = max(map(len, pieces)) + 1
        if (
            codes.LIMIT != len(pieces)
            or codes.LIMIT != 16368
            or not 1 < self.stride <= 256
            or ITEM.itemsize != 16
        ):
            raise ValueError("Not the dialogue archive")
        slab = bytearray(self.stride * len(pieces))
        for k, x in enumerate(pieces):
            if not x:
                raise ValueError("Empty piece")
            p = k * self.stride
            slab[p] = len(x)
            slab[p + 1 : p + 1 + len(x)] = x
        self.table = bytes(slab)
        self.lib, self.binary = compiler()

    def index(self, tokens, address, count, capacity=None):
        n = capacity or len(address)
        if (
            not 0 < n < 2**32
            or address.shape != (len(address), 3)
            or count.shape != (2, PAD + 1)
            or not count.flags.writeable
        ):
            raise ValueError("Rows or counts")
        out = np.empty(n, dtype=ITEM)
        stats = np.zeros(len(FIELDS), dtype="<u8")
        r = self.lib.dialogue_index(
            self.table,
            self.stride,
            array(tokens, "<u2"),
            len(tokens),
            array(address, "<u4", 2),
            len(address),
            out.ctypes.data,
            n,
            array(count, "<u8", 2),
            stats.ctypes.data,
        )
        if r < 0 or r > n:
            raise ValueError(f"Invalid dialogue at index step {r}")
        return out[:r], dict(zip(FIELDS, stats.tolist(), strict=True))

    def gather(self, tokens, items, S, T):
        if min(S, T) < 1 or max(S, T) > 65535 or (S + T) * len(items) > 64 * 2**20:
            raise ValueError("Excessive dimensions")
        x = np.empty((len(items), S), dtype="<i4")
        y = np.empty((len(items), T), dtype="<i4")
        r = self.lib.dialogue_gather(
            self.table,
            self.stride,
            array(tokens, "<u2"),
            len(tokens),
            array(items, ITEM),
            len(items),
            S,
            T,
            x.ctypes.data,
            y.ctypes.data,
        )
        if r:
            raise ValueError(f"Invalid batch at read step {r}")
        return x, y

    def independent(self, row):
        stream = []
        plain = bytearray()
        for raw in row.tolist():
            k = raw & 16383
            if k < codes.LIMIT:
                plain.extend(self.codec.vocabulary[k])
            else:
                stream.extend(map(ord, plain.decode()))
                plain.clear()
                stream.append(END + k - codes.LIMIT)
        if plain or stream[-1] != END:
            raise ValueError("open turn")
        cut = len(stream) - stream[::-1].index(END + 3)
        return stream[:cut], stream[cut:]


def storage(book):
    return np.concatenate([original.symbols(s) for s in book["sources"]])


def checked(pin, live=True):
    if not __debug__ or sha(ROWS) != pin:
        raise ValueError("Check the independent dialogue index hash")
    d = read(ROWS)
    if live and any(sha(k) != value for k, value in d["inputs"].items()):
        raise ValueError("Visual input code changed")
    if any(sha(HERE / name) != h for name, h in d["files"].items()):
        raise ValueError("Changed storage offsets")
    return d
