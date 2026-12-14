"""Screen previously reserved source paragraphs on the full physical FIT stream."""

from __future__ import annotations

from collections import Counter
import ctypes as ct
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import numpy as np
from research import reserve_stream_shaped as panel, prepare_stream_pages as pages
from research.stream_legend import sha, read, write
from research.emit_stream_inline import cpu, receipt
from research.stream_page_index import EDGE

ARCHIVE = "e7015ed425d7379b3bb28eb3db840d8fbae47b0e9a02950a754951062b3edc6b"
SIGNED = "dab5a352d92f3ea5ec5fa22d42982cdb6f0e96605018d57696c5c87a3d52e93c"
WIDTH = 47
BASE = 1_000_003
FILTER = (1 << 26) - 1
RECEIPT = panel.PUBLIC / "overlap.json"
CLOSED = panel.PRIVATE / "witnesses.json"
CPP = "research/screen_stream_shaped.cpp"
BOUND = (
    CPP,
    "research/screen_stream_shaped.py",
    "research/stream_page_index.py",
    "research/stream_page_index.cpp",
    "research/prepare_stream_pages.py",
)
FIELDS = ("glyphs", "records", "retained", "windows", "hash_equal", "equal")


def native():
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "screen.so"
        subprocess.run(
            ["g++", "-O3", "-fPIC", "-shared", "-std=c++17", CPP, "-o", str(target)], check=True
        )
        binary = sha(target)
        f = ct.CDLL(str(target)).screen
    p, n = ct.c_void_p, ct.c_uint32
    f.argtypes = [p, n, n, p, n, n, n, p, p, n, p, p, p, p, n, p, p]
    f.restype = ct.c_int
    return f, binary


def authorize(pin):
    if (
        not __debug__
        or pin != SIGNED
        or sha(panel.CANDIDATES) != SIGNED
        or sha(pages.SOURCE) != ARCHIVE
        or panel.SIZE != WIDTH
    ):
        raise ValueError("External source and pretraining records required")
    candidates = read(panel.CANDIDATES)
    if candidates["bindings"] != panel.bind(panel.RULE) or sha(panel.OPTIONS) != candidates["sources"]:
        raise ValueError("Candidate roster changed")
    fit = read(pages.SOURCE)
    assert sha(pages.DROPPED) == fit["bindings"][str(pages.DROPPED)]
    return dict(
        candidates=pin,
        pretraining=ARCHIVE,
        earlier=panel.LENS,
        code={p: sha(p) for p in BOUND},
        width=WIDTH,
        base=BASE,
    )


def substring_index(texts):
    starts = []
    words = []
    owners = []
    offset = 0
    for j, s in enumerate(texts):
        x = np.asarray(panel.retained(s), dtype="<u4")
        if len(x) < WIDTH:
            continue
        starts.append(np.arange(offset, offset + len(x) - WIDTH + 1, dtype="<u4"))
        words.append(x)
        owners.append(np.full(len(x), j, dtype="<u4"))
        offset += len(x)
    if not starts or not 0 < offset < 2**32:
        raise ValueError("Invalid screening pool")
    letters = np.concatenate(words)
    index = np.concatenate(starts)
    values = np.zeros(len(index), dtype="<u8")
    for i in range(WIDTH):
        values *= BASE
        values += letters[index + i]
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    probe = np.zeros((FILTER + 1) // 8, dtype="u1")
    addresses = (sorted_values & FILTER).astype(np.uint32)
    np.bitwise_or.at(probe, addresses >> 3, (1 << (addresses & 7)).astype("u1"))
    return sorted_values, probe, letters, index[order], np.concatenate(owners)


class Screen:
    def __init__(self, texts):
        self.keep = np.fromiter((panel.retain(chr(i)) for i in range(EDGE)), dtype="<u4", count=EDGE)
        self.count = len(texts)
        self.values, self.probe, self.letters, self.address, self.owners = substring_index(texts)
        self.fn, self.code = native()

    def run(self, reader, index, excluded):
        hit = np.zeros((self.count, 4), "<u8")
        stats = np.zeros(6, "<u8")
        ids = reader.inputs[index]
        first = 0
        assert len(ids) < 2**32 and ids.dtype == np.uint16 and ids.flags.c_contiguous
        for stop, n in [*excluded, (len(ids), 0)]:
            if not first <= stop <= stop + n <= len(ids) or n == 0 and stop != len(ids):
                raise ValueError("Invalid block")
            if stop > first:
                result = self.fn(
                    *reader.header,
                    ids.ctypes.data,
                    len(ids),
                    first,
                    stop,
                    self.keep.ctypes.data,
                    self.values.ctypes.data,
                    len(self.values),
                    self.probe.ctypes.data,
                    self.letters.ctypes.data,
                    self.address.ctypes.data,
                    self.owners.ctypes.data,
                    self.count,
                    hit.ctypes.data,
                    stats.ctypes.data,
                )
                if result:
                    raise ValueError(f"Corrupt archive or rolling state ({result})")
            first = stop + n
        assert stats[-1] == hit[:, 0].sum() and stats[-2] >= stats[-1]
        return {k: int(v) for k, v in zip(FIELDS, stats, strict=True)}, hit

    def confirm(self, codec, pool, hit, texts):
        # Independent Python decoding of the first witness of every positive pair.
        cache = {}
        keep = {}
        for q in np.flatnonzero(hit[:, 0]):
            num, a, start, which = map(int, hit[q])
            if a not in cache:
                assert pool[a] == pages.START
                cursor = a + 1
                while cursor < len(pool) and pool[cursor] != pages.END:
                    cursor += 1
                assert cursor < len(pool)
                source = codec.decode(pool[a + 1 : cursor].tolist())
                cache[a] = panel.retained(source)
            expected = cache[a][start : start + WIDTH]
            assert len(expected) == WIDTH and expected == self.letters[which : which + WIDTH].tolist()
            query = panel.retained(texts[q])
            assert int(self.owners[which]) == int(q)
            offset = next(j for j in range(len(query) - WIDTH + 1) if query[j : j + WIDTH] == expected)
            keep[str(q)] = dict(
                start=a, position=start, query=offset, equal=num, digest=panel.signature(expected)
            )
        return keep


def probes(codec, pools, omitted):
    # An independent positive probe from the first qualifying record of each
    # collection, taken before the C++ scan. No new text is retained.
    result = []
    for k, name in enumerate(pages.GROUPS):
        skip = dict(omitted[name])
        pool = pools.inputs[k]
        pos = 0
        while pos < len(pool):
            if pos in skip:
                pos += skip[pos]
                continue
            assert pool[pos] == pages.START
            j = pos + 1
            while pool[j] != pages.END:
                j += 1
            a = panel.retained(codec.decode(pool[pos + 1 : j].tolist()))
            if len(a) >= WIDTH + 12:
                offset = (len(a) - WIDTH) // 2
                # Keep the source raw rather than folding a second time.
                text = codec.decode(pool[pos + 1 : j].tolist())
                positions = [t for t, c in enumerate(text) if panel.retain(c)]
                fragment = text[positions[offset] : positions[offset + WIDTH - 1] + 1]
                assert panel.retained(fragment) == a[offset : offset + WIDTH]
                result.append(fragment)
                break
            pos = j + 1
        assert len(result) == k + 1
    return result


def cohort(rows, hit):
    counts = Counter()
    for x, y in zip(rows, hit, strict=True):
        for label in ("all", x["language"], x.get("track")):
            if label:
                counts[label + "_rows"] += 1
                counts[label + "_hits"] += int(y)
    return dict(counts)


def main(pin):
    begin = perf_counter()
    root = cpu()
    bindings = authorize(pin)
    if CLOSED.exists() or RECEIPT.exists():
        raise ValueError("Preserve the original check")
    info = pages.authenticated(ARCHIVE)
    omitted = read(pages.DROPPED)
    codec, _ = pages.lexicon()
    pools = pages.reader(codec, "fit")
    candidates = read(panel.OPTIONS)
    earlier = panel.prior.inputs(panel.LENS)
    assert len(earlier) == 513
    values = [x["context"] for x in candidates + earlier]
    n = len(candidates)
    m = len(values)
    values += probes(codec, pools, omitted)
    search = Screen(values)
    print("search", n, m, len(search.address), flush=True)
    groups = {}
    witnesses = {}
    found = np.zeros(len(values), bool)
    for k, name in enumerate(pages.GROUPS):
        start = perf_counter()
        stat, hits = search.run(pools, k, omitted[name])
        actual = info["fit"]["groups"][name]
        assert stat["records"] == actual["records"] and stat["glyphs"] == actual["glyphs"]
        assert hits[m + k, 0] > 0
        witnesses[name] = search.confirm(codec, pools.inputs[k], hits, values)
        assert len(witnesses[name]) == int((hits[:, 0] > 0).sum())
        found |= hits[:, 0] > 0
        groups[name] = dict(
            **stat,
            seconds=perf_counter() - start,
            positive_probe=True,
            candidates=int((hits[:n, 0] > 0).sum()),
            earlier=int((hits[n:m, 0] > 0).sum()),
            unique_verified=len(witnesses[name]),
        )
        print(name, stat["glyphs"], len(witnesses[name]), round(perf_counter() - start, 3), flush=True)
    assert found[m:].all()
    totals = {key: sum(d[key] for d in groups.values()) for key in FIELDS}
    assert totals["records"] == 9258002 and totals["glyphs"] == 14692328578
    write(CLOSED, dict(witnesses=witnesses, flags=found[:m].tolist()))
    report = dict(
        bindings=bindings,
        binary=search.code,
        table=sha256_bytes(pools.table),
        keep=sha256_bytes(search.keep),
        candidates=cohort(candidates, found[:n]),
        earlier=cohort(earlier, found[n:m]),
        groups=groups,
        totals=totals,
        query_windows=len(search.address),
        witnesses=sha(CLOSED),
        cost=receipt(root, begin),
    )
    assert not report["cost"]["swap_bytes"] and report["cost"]["seconds"] < 5400
    write(RECEIPT, report)
    print("screened", sha(RECEIPT), report["cost"], flush=True)


def sha256_bytes(x):
    import hashlib

    return hashlib.sha256(x).hexdigest()


if __name__ == "__main__":
    main(sys.argv[1])
