"""Recount the teaching alignment from UTF-8 leading bytes in the pieces."""

import hashlib
import sys
from time import perf_counter
import numpy as np

from radial.stream_actions import Alphabet
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import write, sha
from . import index


REPORT = index.PUBLIC / "recount.json"


def final_bytes(raw, widths):
    """Find scalar end bytes without computing codepoints or searching prefix sums."""
    b = np.frombuffer(raw, dtype="u1")
    assert len(b) and widths.sum() == len(b)
    ends = np.ones(len(b), dtype=bool)
    ends[:-1] = (b[1:] & 0xC0) != 0x80
    owners = np.repeat(np.arange(len(widths), dtype="u4"), widths)
    assert ends.sum() == len(raw.decode("utf8"))
    return owners[ends]


def main(pin):
    start = perf_counter()
    root = cpu()
    if REPORT.exists():
        raise FileExistsError(REPORT)
    r, rows = index.certify(pin)
    alphabet = Alphabet.qwen(None)
    ids = np.fromfile(index.DIRECTORY / "pieces", "<u4")
    ends = np.memmap(index.DIRECTORY / "endings", "<u4", "r")
    sizes = np.fromiter(map(len, alphabet.words), "i4")
    s = hashlib.sha256()
    equal = extra = length = 0
    for row in rows:
        s.update(row.tobytes())
        base = int(row["base"])
        cell = int(row["first"])
        for field, n in (
            (int(row["nq"]), int(row["question"])),
            (int(row["np"]), int(row["total"] - row["question"])),
        ):
            part = ids[base : base + field]
            raw = b"".join(map(alphabet.words.__getitem__, part.tolist()))
            expected = final_bytes(raw, sizes[part])
            assert len(expected) == n and np.array_equal(ends[cell : cell + n], expected + base)
            delta = np.diff(expected.astype("i8"), prepend=-1)
            equal += int((delta == 0).sum())
            extra += int((delta > 1).sum())
            length += n
            s.update(hashlib.sha256(raw).digest())
            cell += n
            base += field + 1
    assert length == len(ends) == r["scalars"] and s.hexdigest() == r["original_sha256"]
    assert equal == sum(v["shared"] for v in r["collections"].values())
    assert extra == sum(v["multiple"] for v in r["collections"].values())
    write(
        REPORT,
        dict(
            index=pin,
            program=sha("research/pooled_reader/unicode_check.py"),
            source_bytes=s.hexdigest(),
            cells=length,
            shared=equal,
            extra=extra,
            rows=len(rows),
            cost=receipt(root, start),
        ),
    )
    print("recount", length, sha(REPORT))


if __name__ == "__main__":
    main(*sys.argv[1:])
