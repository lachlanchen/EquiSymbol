"""Inventory every camera question and potential result before a reader is loaded."""

from collections import defaultdict
from time import perf_counter
import json
from hashlib import sha256
import sys
from research import emit_stream_scroll as run
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write


def main(source):
    start = perf_counter()
    cg = cpu()
    dest = run.PUBLIC / "schedule.json"
    if source != run.SOURCE or dest.exists():
        raise ValueError("Changed run")
    info = run.data.enrolled(source)
    rows = 0
    stats = defaultdict(lambda: defaultdict(int))
    fingerprint = sha256()
    maximum = 0
    for r, q, p in run.sources(info):
        rows += 1
        fingerprint.update(json.dumps(r, sort_keys=True).encode())
        group = stats[r["lang"] + "-" + r["view"]]
        group["questions_with_controls"] += 1
        group["answers"] += 6
        group["singletons"] += int(len(q) + len(p) <= 960)
        group["requested_glyphs"] += sum(r["sizes"])
        last = 0
        maximum = max(maximum, len(p))
        for kind, a, n in run.plan(*r["sizes"]):
            group[kind] += 1
            if kind == "window":
                if a:
                    assert last - a >= 192
                last = a + n
            group["bands"] += 1
            group["cells"] += n * 96
            group["bytes"] += n * 384
            group["scores"] += n * 96 - 4560 if n >= 96 else n * (n + 1) // 2
        assert last == len(p)
    assert rows == run.ROWS
    result = dict(
        inputs=source,
        rows=rows,
        order=fingerprint.hexdigest(),
        totals=dict(stats),
        maximum=maximum,
        code={f: sha(f) for f in run.CODE + ["research/check_stream_scroll_inputs.py"]},
        cost=receipt(cg, start),
    )
    write(dest, result)
    print(sha(dest), result["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
