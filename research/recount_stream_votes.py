"""Count 47-character matches from 24-character samples of each *book*.

The primary implementation rolls a full 47-character hash of every chunk.
This check aligns only on the document side, indexes all starts in the
queries, and uses candidate equality after bilateral extension.
"""

from __future__ import annotations

import ctypes as ct
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import unicodedata as ud
import numpy as np
from research import scan_stream_votes as core
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

CPP = "research/recount_stream_votes.cpp"
DOC = core.pool.PUBLIC / "recount.json"
CODE = (CPP, "research/recount_stream_votes.py", *core.CODE)
WIDTH = 47


def single(i):
    c = chr(i)
    if ud.category(c)[0] not in {"L", "M", "N"}:
        return 0
    f = c.casefold()
    return ord(c if len(f) != 1 else f)


def kernel():
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "recount.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                "-Wall",
                "-Wextra",
                "-Werror",
                CPP,
                "-o",
                str(target),
            ],
            check=True,
        )
        digest = sha(target)
        library = ct.CDLL(str(target))
    f = library.recount
    p, z = ct.c_void_p, ct.c_uint32
    f.argtypes = [p, z, z, p, z, p, z, p, p, p, z, z, p, p]
    f.restype = ct.c_int
    return f, digest


class Independent:
    def __init__(self, texts):
        self.fn, self.binary = kernel()
        self.keep = np.fromiter(map(single, range(0x110000)), dtype="<u4")
        self.count = len(texts)
        values = [[k for c in t if (k := single(ord(c)))] for t in texts]
        ends = [0, *np.cumsum([len(x) for x in values], dtype=np.int64)]
        assert self.count and ends[-1] < 2**31
        self.offset = np.array(ends, dtype="<u4")
        self.letters = np.asarray([a for s in values for a in s], dtype="<u4")

    def run(self, reader, k, removed):
        source = reader.inputs[k]
        assert source.dtype == np.uint16 and source.flags.c_contiguous and 0 < len(source) < 2**32
        assert all(0 <= a < a + b <= len(source) for a, b in removed)
        holes = np.asarray(removed, dtype="<u4").reshape(-1, 2)
        found = np.zeros(self.count, dtype=np.uint8)
        counts = np.zeros(5, dtype="<u8")
        ret = self.fn(
            *reader.header,
            source.ctypes.data,
            len(source),
            holes.ctypes.data,
            len(holes),
            self.keep.ctypes.data,
            self.letters.ctypes.data,
            self.offset.ctypes.data,
            self.count,
            len(self.letters),
            found.ctypes.data,
            counts.ctypes.data,
        )
        if ret:
            raise ValueError(f"Independent source scan failed with code {ret}")
        return dict(
            zip(("records", "glyphs", "retained", "windows", "blocks"), map(int, counts), strict=True)
        ), found.astype(bool)


def verify(source, language):
    t = perf_counter()
    cg = cpu()
    if DOC.exists():
        raise ValueError("Preserve verification")
    rows = core.candidates(source)
    doubled = core.doubled(rows)
    original = core.opened(language, source)
    archive = read(core.REPORT)
    data = core.scan.pages
    meta = data.authenticated(core.scan.ARCHIVE)
    removed = read(data.DROPPED)
    assert sha(data.DROPPED) == meta["bindings"][str(data.DROPPED)]
    codec, _ = data.lexicon()
    readers = data.reader(codec, "fit")
    texts = [p for _, p in doubled]
    n = len(texts)
    texts.extend(core.scan.probes(codec, readers, removed))
    layer = Independent(texts)
    assert (np.diff(layer.offset)[:n] < WIDTH).tolist() == original["short"]
    flags = np.zeros(len(texts), bool)
    totals = {}
    counts = {}
    for k, tag in enumerate(data.GROUPS):
        start = perf_counter()
        stats, hits = layer.run(readers, k, removed[tag])
        assert hits[n + k]
        for name in ("records", "glyphs", "retained", "windows"):
            assert stats[name] == archive["notes"][tag][name], (tag, name)
            totals[name] = totals.get(name, 0) + stats[name]
        assert set(np.flatnonzero(hits)) == set(map(int, original["spots"][tag])), tag
        flags |= hits
        counts[tag] = dict(
            hits=int(hits[:n].sum()),
            control=True,
            blocks=stats["blocks"],
            seconds=perf_counter() - start,
        )
        print(tag, counts[tag], flush=True)
    assert flags[n:].all() and flags[:n].tolist() == original["used"]
    write(
        DOC,
        dict(
            source=source,
            primary=language,
            private=archive["local"],
            code={k: sha(k) for k in CODE},
            binary=layer.binary,
            totals=totals,
            matches=int(flags[:n].sum()),
            readings=n,
            probes=len(texts) - n,
            groups=counts,
            cost=receipt(cg, t),
        ),
    )
    print(totals, sha(DOC))


if __name__ == "__main__":
    verify(*sys.argv[1:])
