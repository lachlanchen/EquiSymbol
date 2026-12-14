"""A retrospective label-only diagnosis. No tuning or model execution."""

import gzip
from collections import Counter
from pathlib import Path
import json

from research.stream_legend import read, sha, write

HERE = "research/check_stream_open_neighbors.py"
BASE = Path("evidence/stream-v1/open-print")
PRIVATE = Path(".local/stream-v1/open-print")
PIN = "80f93655363ee205f1fc55848362b8fbf7a03ff338bfb81532f111345991cf6c"


def adjacent(targets, j):
    a, b, x, y = targets[j]
    return any(
        abs(bb + yy - b - y) < 30 and max(0, a - xx, aa - x) <= 12
        for i, (aa, bb, xx, yy) in enumerate(targets)
        if i != j
    )


def load(file, pin):
    assert sha(file) == pin
    with gzip.open(file, "rt") as stream:
        for s in stream:
            yield json.loads(s)


def main():
    assert __debug__ and sha(BASE / "verification.json") == PIN
    note = read(BASE / "verification.json")
    assert sha(BASE / "result.json") == note["result"] and sha(BASE / "sources.json") == note["source"]
    scores = read(BASE / "result.json")
    docs = read(BASE / "sources.json")
    totals = Counter()
    by_page = Counter()
    first = {}
    for t, v in zip(
        load(PRIVATE / "roster/reference.jsonl.gz", docs["reference"]),
        load(PRIVATE / "scores.jsonl.gz", scores["rows"]),
        strict=True,
    ):
        assert t["id"] == v["id"] and t["group"] == v["group"]
        if not t.get("ink"):
            continue
        clean = set(v["arms"]["detect"]["detection"]["clean"])
        for k in range(len(t["ink"])):
            category = "close" if adjacent(t["ink"], k) else "apart"
            hit = k in clean
            totals[category, hit] += 1
            first.setdefault("hit" if hit else "miss", (v["id"], k))
            if not hit:
                by_page[v["id"]] += 1
    assert sum(totals.values()) == scores["cbeta"]["detection"]["detect"]["truth"]
    assert sum(by_page.values()) == scores["cbeta"]["detection"]["detect"]["missed"]
    result = dict(
        verification=PIN,
        script=sha(HERE),
        first=first,
        maximum_horizontal_gap=12,
        strict_vertical_center_gap=15,
        pages_with_misses=len(by_page),
        groups={k: dict(hit=totals[k, True], miss=totals[k, False]) for k in ("close", "apart")},
    )
    dst = BASE / "adjacency.json"
    if dst.exists():
        assert read(dst) == json.loads(json.dumps(result))
    else:
        write(dst, result)
    print(sha(dst), result["groups"])


if __name__ == "__main__":
    main()
