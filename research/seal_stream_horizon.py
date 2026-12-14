"""Size both languages before training. No answer key or model execution."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
import json
import sys
from time import perf_counter

from research import emit_stream_horizon as run
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

TARGET = run.PUBLIC / "requests.json"
CODE = (
    *run.CODE,
    "research/seal_stream_horizon.py",
    "research/check_stream_horizon.py",
    "research/grade_stream_horizon.py",
    "research/time_stream_horizon.py",
    "radial/quote_horizon.py",
)


def main(reg):
    start = perf_counter()
    cg = cpu()
    if not __debug__ or reg != run.REG or sha(run.train.REG) != reg or TARGET.exists():
        raise ValueError("Require original approved order")
    course = read(run.train.REG)
    assert run.train.manifest(course["compiled"]) == course
    codes = {k: sha(k) for k in CODE}
    counts = defaultdict(Counter)
    h = sha256()
    for row, q, p in run.requests():
        h.update((json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode())
        key = row["collection"] + "_" + row["lang"]
        n = len(p)
        assert len(q) <= 576 and n <= 16368
        counts[key].update(
            requests=1,
            cells=n + len(q),
            paragraph=n,
            actions=4,
            extended=int(len(q) + n > 960),
            candidate_pairs=n * (n + 1) // 2,
            endpoint_bytes=n * 66 * 4,
            control_bytes=n * 96 * 4,
        )
    total = sum(counts.values(), Counter())
    assert total["requests"] == 6566
    cost = receipt(cg, start)
    assert cost["swap_bytes"] == 0 and cost["seconds"] < 7200
    write(
        TARGET,
        dict(
            fit=reg,
            xquad=run.XQUAD,
            mlqa=run.MLQA,
            counts=counts,
            total=total,
            order=h.hexdigest(),
            code=codes,
            cost=cost,
        ),
    )
    print(sha(TARGET), total)


if __name__ == "__main__":
    main(*sys.argv[1:])
