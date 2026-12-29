"""Check every answer and decision exactly and itemize floating score differences."""

from collections import Counter
import math
from .study import c

FIRST = "88357e22448984dbc0e73264ad6a8f6d4daa2e1f16742e65ce32f4c4dab1b2da"
REPLAY = "3af254762bc390eb2436f55a3b52f515731df47ed3d288a5e54ddd45b7f9a402"


def compare(before, after):
    rows = 0
    outputs = 0
    changed = 0
    columns = Counter()
    maximum = Counter()
    total = 0
    for initial, current in zip(before, after, strict=True):
        rows += 1
        assert initial.keys() == current.keys() == {"id", "chosen", "arms"}
        assert initial["id"] == current["id"] and initial["chosen"] == current["chosen"]
        assert initial["arms"].keys() == current["arms"].keys()
        for arm, x in initial["arms"].items():
            outputs += 1
            y = current["arms"][arm]
            assert x.keys() == y.keys()
            for k, v in x.items():
                if k != "trace":
                    assert y[k] == v
            old = x.get("trace", [])
            new = y.get("trace", [])
            changed += int(old != new)
            for left, right in zip(old, new, strict=True):
                total += 1
                assert len(left) == len(right) == 8 and left[:3] == right[:3]
                for column, (u, v) in enumerate(
                    zip(left[3:], right[3:], strict=True), 3
                ):
                    assert math.isfinite(u) and math.isfinite(v)
                    if u != v:
                        columns[str(column)] += 1
                        maximum[str(column)] = max(maximum[str(column)], abs(u - v))
    return dict(
        rows=rows,
        outputs=outputs,
        steps=total,
        differing_traces=changed,
        columns=columns,
        max_abs=maximum,
        exact_discrete=True,
    )


def report(folder, files):
    def lines(key):
        return c.consume(folder / key, files[key])

    assert files["calls.gz"] == FIRST and files["repeat.gz"] == REPLAY
    return {
        name: compare(lines("calls.gz"), lines(name))
        for name in ("repeat.gz", "meter.gz")
    }
