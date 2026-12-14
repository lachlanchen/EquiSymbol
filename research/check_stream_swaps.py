"""Rebuild every support and read each anonymous answer before reference access."""

from __future__ import annotations
from collections import Counter
from contextlib import ExitStack
import sys
from time import perf_counter
from zipfile import ZipFile
from research import emit_stream_swaps as emit, grade_stream_glance as grade
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

run = grade.run
REPORT = emit.fit.PUBLIC / "verification.json"
SOURCE = (
    "research/check_stream_swaps.py",
    "research/grade_stream_glance.py",
    "research/grade_stream_page_quotation.py",
    "radial/stream_edges.py",
)


def verify(data, info, joint):
    it = iter(data)
    grouped = {}
    counts = Counter()
    used = set()
    drift = 0.0
    ties = cells = 0
    with ExitStack() as stack:
        archive = stack.enter_context(ZipFile(emit.PRIVATE / "answers.zip"))
        files = {a: stack.enter_context((emit.PRIVATE / (a + ".logits")).open("rb")) for a in emit.NAMES}
        for section in run.SECTIONS:
            rows = []
            for addr, q, p in run.roster(section, joint):
                row = next(it)
                assert row == addr | dict(arms=row["arms"], scores=row["scores"])
                required = set(emit.scheduled(row))
                assert required == set(row["scores"]) == set(row["arms"])
                for arm, x in row["arms"].items():
                    assert x["arm"] == arm
                    legal, equal, d = grade.check(archive, p, x, files, row)
                    drift = max(drift, d)
                    counts[arm] += 1
                    counts["legal"] += legal
                    counts["actions"] += 1
                    ties += int(equal > 1)
                    cells += x["length"]
                    used.add(x["rgba"])
                counts[section] += 1
                rows.append(row)
            grouped[section] = rows
            print("verified", section, cells, drift, flush=True)
        assert next(it, None) is None and all(not f.read(1) for f in files.values())
        assert set(archive.namelist()) == used and len(archive.namelist()) == len(used) == info["unique"]
        assert info["counts"] == counts
    return grouped, dict(**counts, cells=cells, drift=drift, tied=ties)


def main(pin):
    start = perf_counter()
    root = cpu()
    if REPORT.exists():
        raise ValueError("Preserve previous verification")
    info, items = emit.closed(pin)
    _, joint = run.lexicon()
    _, stats = verify(items, info, joint)
    doc = dict(freeze=pin, verified=stats, code={k: sha(k) for k in SOURCE}, cost=receipt(root, start))
    assert doc["cost"]["swap_bytes"] == 0
    write(REPORT, doc)
    print(sha(REPORT), stats, doc["cost"], flush=True)


def verified(pin, check):
    if not __debug__ or not pin or not check or sha(REPORT) != check:
        raise ValueError("Expected completed independent input and answer check")
    doc = read(REPORT)
    assert doc["freeze"] == pin and doc["code"] == {k: sha(k) for k in SOURCE}
    info, items = emit.closed(pin)
    assert all(doc["verified"][k] == v for k, v in info["counts"].items())
    return items


if __name__ == "__main__":
    main(*sys.argv[1:])
