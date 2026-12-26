"""Hold the first answer fixed when both searches selected the identical page.

An exploratory sensitivity check. No new model calls or reference reads.
"""

from collections import Counter
from hashlib import sha256
import gzip
import json
import sys

from . import study as s


def counts(rows):
    table = Counter(
        ("same" if r["same"] else "changed", bool(r["previous"]), bool(r["joint"]))
        for r in rows
    )
    assert len(rows) % 2 == 0
    controls = {
        "old": [r["previous"] for r in rows],
        "new": [r["joint"] for r in rows],
        "common": [r["previous" if r["same"] else "joint"] for r in rows],
    }
    pairs = {}
    for k, val in controls.items():
        z = [x and y for x, y in zip(val[::2], val[1::2], strict=True)]
        pairs[k] = dict(requests=sum(val), pairs=sum(z))
        if k == "new":
            actual = z
        if k == "common":
            assert actual == z
    return dict(
        counts=pairs,
        transitions={
            key: [
                [table[key, old, new] for new in (False, True)]
                for old in (False, True)
            ]
            for key in ("same", "changed")
        },
    )


def report(pin):
    summary = s.path("recount").read_bytes()
    assert sha256(summary).hexdigest() == pin
    x = json.loads(summary)
    raw = s.path("result").read_bytes()
    assert x["passed"] and sha256(raw).hexdigest() == x["result"]
    codes = json.loads(raw)
    data = s.GRADES.read_bytes()
    digest = sha256(data).hexdigest()
    assert digest == codes["ledger"]
    items = [json.loads(line) for line in gzip.decompress(data).splitlines()]
    assert len(items) == x["cases"] == 640
    assert all(
        (r["pair"], r["slot"]) == divmod(i, 2)
        and r["same"] == (r["winners"]["raw"] == r["winners"]["adjusted"])
        for i, r in enumerate(items)
    )
    result = {}
    for lib, part in codes["libraries"].items():
        chosen = [r for r in items if lib == "pooled" or r["library"] == lib]
        assert sum(r["same"] for r in chosen) == part["shared"]
        record = counts(chosen)
        for before, name in (("previous", "old"), ("joint", "new")):
            assert part["measured"][before] == record["counts"][name]
        result[lib] = record
    return dict(
        exploratory=True,
        transitions="Rows old, columns new. First failure, then success.",
        common="Reuse earlier grades for shared inputs",
        recount=pin,
        grades=digest,
        source=sha256(s.R.joinpath("unchanged.py").read_bytes()).hexdigest(),
        libraries=result,
    )


if __name__ == "__main__":
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2))
