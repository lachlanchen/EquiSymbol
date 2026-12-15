"""Full short strings and 47-scalar windows, retaining document boundaries."""

from pathlib import Path
from tempfile import TemporaryDirectory
import ctypes as ct
import subprocess
import numpy as np
from research import screen_stream_written_transfer as prior
from research.stream_legend import sha

old = prior.scan
CPP = Path("research/screen_ilm_external.cpp")


def compile_kernel():
    with TemporaryDirectory() as tmp:
        library = Path(tmp) / "screen.so"
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-fPIC", "-shared", str(CPP), "-o", str(library)], check=True
        )
        binary = sha(library)
        call = ct.CDLL(str(library)).screen
    p, n = ct.c_void_p, ct.c_uint32
    call.argtypes = [p, n, n, p, n, n, n, p, p, n, p, p, p, p, n, p, p]
    call.restype = ct.c_int
    return call, binary


def retained(text):
    return old.panel.retained(text)


def parts(text):
    ids = retained(text)
    if len(ids) < 8:
        raise ValueError("Require 8 normalized characters")
    width = min(len(ids), 47)
    for j in range(len(ids) - width + 1):
        yield ids[j : j + width]


class Screen(old.Screen):
    def __init__(self, texts):
        self.keep = np.fromiter(
            (old.panel.retain(chr(i)) for i in range(old.EDGE)), dtype="<u4", count=old.EDGE
        )
        self.count = len(texts)
        owners = []
        needles = []
        for j, s in enumerate(texts):
            for row in parts(s):
                owners.append(j)
                needles.append([len(row), *row, *([0] * (47 - len(row)))])
        if not 0 < len(owners) < 2**32:
            raise ValueError("Invalid panel")
        self.letters = np.array(needles, dtype="<u4")
        self.owners = np.asarray(owners, dtype="<u4")
        values = np.zeros(len(owners), "<u8")
        x = np.arange(len(values))
        w = self.letters[:, 0]
        for i in range(8):
            values *= old.BASE
            values += self.letters[x, w - 7 + i]
        self.address = np.argsort(values, kind="stable").astype("<u4")
        self.values = values[self.address]
        y = (self.values & old.FILTER).astype("<u4")
        self.probe = np.zeros((old.FILTER + 1) // 8, "u1")
        np.bitwise_or.at(self.probe, y >> 3, (1 << (y & 7)).astype("u1"))
        self.fn, self.code = compile_kernel()

    def confirm(self, codec, pool, hit, texts):
        """Decode every first match in Python, with no dependence on the C++ word table."""
        verified = {}
        for j in np.flatnonzero(hit[:, 0]):
            count, index, offset, at = map(int, hit[j])
            assert pool[index] == old.pages.START and j == self.owners[at]
            end = index + 1
            while pool[end] != old.pages.END:
                end += 1
            text = codec.decode(pool[index + 1 : end].tolist())
            row = self.letters[at]
            truth = row[1 : 1 + int(row[0])].tolist()
            assert truth in parts(texts[j]) and retained(text)[offset : offset + len(truth)] == truth
            verified[str(j)] = dict(
                index=index, offset=offset, count=count, hash=old.panel.signature(truth)
            )
        return verified
