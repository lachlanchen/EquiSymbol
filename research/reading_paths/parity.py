"""Reverse every path. Re-count background votes and all unit-evidence rectangles."""

from base64 import b64decode
from ctypes import c_int, c_uint32, CDLL
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

import numpy as np

from equisymbol.document_eye import index as ix, postings, observe, volume_store
from research.reading_library import seal, search
from . import study as p, rank
from .study import b, c, ed

CPP = p.R / "reverse.cpp"
PIN = "25e9baf29a60f94ada28fbdf304a7e5d88a4d33e0d76da47711b94e50edc57f8"
TOLERANCE = 1e-10


@lru_cache(maxsize=1)
def kernel():
    vector = postings.vector
    body = c.check(CPP, PIN).read_bytes()
    with TemporaryDirectory(prefix="reverse_mark_") as directory:
        cwd = Path(directory).resolve()
        lib = cwd / "lattice.so"
        subprocess.run(
            ["/usr/bin/c++", *postings.FLAGS, "-x", "c++", "-", "-o", str(lib)],
            input=body,
            cwd=cwd,
            env={"PATH": "/usr/bin:/bin", "TMPDIR": str(cwd), "LANG": "C"},
            timeout=45,
            check=True,
        )
        native = CDLL(str(lib))
    fn = native.backwards
    fn.argtypes = [
        c_int,
        c_int,
        c_uint32,
        vector(np.uint32),
        vector(np.uint32),
        vector(np.uint32),
        vector(np.int32, 2),
        vector(np.int32, 2),
        vector(np.int64, 2),
        vector(np.float64, 3),
        vector(np.float64, 2, True),
    ]
    fn.restype = c_int
    den = native.denominators
    den.argtypes = [vector(np.float64, 3, True)]
    den.restype = c_int
    logs = np.zeros((97, 8193, 2))
    assert den(logs) == 0
    return fn, logs


def counts(parts):
    totals = np.zeros((2, 7900), np.int64)
    totals[0, :] = 255
    totals[1, :] = 1
    for part in parts:
        for i, (u, v) in enumerate(zip(part.offsets, part.offsets[1:])):
            postings = part.codes[u:v]
            totals[0, i] += int((postings & 255).sum(dtype=np.int64))
            totals[1, i] += int(((postings >> 8) & 1).sum(dtype=np.int64))
    return totals


def prepare(x):
    lines = []
    weights = []
    for row in x:
        labels = list(map(int, row[:5]))
        raw = row[5:10].astype(np.float64)
        weights0 = raw * (255.0 / raw.sum())
        num = np.floor(weights0).astype(np.int32)
        for idx in sorted(range(5), key=lambda k: num[k] - weights0[k])[
            : 255 - int(num.sum())
        ]:
            num[idx] += 1
        if any(a >= 0 and w for a, w in zip(labels, num, strict=True)):
            assert num.sum() == 255
            lines.append(labels)
            weights.append(num)
    return np.array(lines, np.int32), np.array(weights, np.int32)


def reverse(parts, prior, marks):
    fn, logs = kernel()
    ids, mass = prepare(marks)
    assert prior.shape == (2, 7900)
    result = []
    for part in parts:
        table = np.full((len(part.end), 4), -np.inf)
        if len(ids):
            assert (
                fn(
                    len(table),
                    len(ids),
                    len(part.codes),
                    part.end,
                    part.offsets,
                    part.codes,
                    ids,
                    mass,
                    prior,
                    logs,
                    table,
                )
                == 0
            )
        result.append(table)
    return np.concatenate(result).T


def single_run(parts, records, stored):
    prior = counts(parts)
    assert len(records) == len(stored)
    maximum = 0.0
    positions = off = near = exact = 0
    margins = []
    for i, (r, a) in enumerate(zip(records, stored, strict=True)):
        data = b64decode(r["signal"], validate=True)
        assert i == r["i"] and c.digest(data) == r["sha"]
        q = np.frombuffer(data, "<f4").reshape(-1, observe.CHANNELS)
        check = reverse(parts, prior, q)
        original = a[:4]
        assert check.shape == original.shape
        assert np.array_equal(np.isneginf(check), np.isneginf(original))
        mask = np.isfinite(check)
        assert (
            np.array_equal(mask, np.isfinite(original)) and not np.isnan(original).any()
        )
        drift = np.max(np.abs(check[mask] - original[mask]), initial=0.0)
        maximum = max(maximum, float(drift))
        assert maximum < TOLERANCE
        off += int((~mask).sum())
        positions += mask.size
        for s, t in zip(original, check, strict=True):
            best = int(np.argmax(s))
            if best == int(np.argmax(t)):
                exact += 1
            else:
                assert (
                    np.isfinite(s[best])
                    and abs(t[best] - np.max(t)) < TOLERANCE
                    and abs(s[best] - s[np.argmax(t)]) < TOLERANCE
                )
                near += 1
            if np.isfinite(s[best]) and np.isfinite(np.partition(s, -2)[-2]):
                margins.append(float(s[best] - np.partition(s, -2)[-2]))
        if (i + 1) % 96 == 0:
            print(i + 1, "of", len(records), maximum, near, flush=True)
    return dict(
        n=len(records),
        queries=len(records) * 4,
        ties_within_tolerance=near,
        first_identical=exact,
        prior=c.digest(prior.tobytes()),
        positions=positions,
        off=off,
        max_bits=maximum,
        smallest_positive_margin=min((v for v in margins if v > 0), default=None),
        zero_margins=margins.count(0.0),
    )


def load(frozen):
    table = b.read("books", p.BOOKS)
    parts = []
    for key in ed.ALL:
        part, _ = volume_store.read(
            b.file(table, key + ".eqbook"),
            book=table["volumes"][key]["source"],
            reader=table["reader"],
        )
        parts.append(part.index)
    web = b.read("seal", frozen["web"])
    data = b.read("search", web["search"])
    return parts, [ix.Index(**seal.load_file(data, search.INDEX))]


def main(pin):
    t, bindings = p.begin(
        "parity",
        CPP,
        p.R / "parity.py",
        p.path("rank"),
        p.R / "rank.py",
        b.path("books"),
        b.path("seal"),
        b.path("search"),
        b.R / "seal.py",
        b.R / "search.py",
        p.S / "observe.py",
        p.S / "postings.py",
        p.S / "volume_store.py",
        p.S / "index.py",
    )
    record = p.read("rank", pin)
    assert record["modes"][:4] == list(p.ORDERED)
    arrays = p.arrays(record, rank.DATA)
    ledger = p.rows(record, rank.VOTES)
    books, photos = load(record)
    assert len(ledger) == 1328
    for i, r in enumerate(ledger[512:]):
        a, b0 = record["starts"][r["book"]]
        assert i == r["i"] and np.array_equal(
            arrays["within"][i, :4, : b0 - a], arrays["global"][i, :4, a:b0]
        )
    first = single_run(photos, ledger[:512], arrays["web"])
    second = single_run(books, ledger[512:], arrays["global"])
    p.publish(
        "parity",
        t,
        bindings,
        rank=pin,
        web=first,
        books=second,
        abs_tolerance_bits=TOLERANCE,
        exact_winners=first["ties_within_tolerance"]
        == second["ties_within_tolerance"]
        == 0,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
