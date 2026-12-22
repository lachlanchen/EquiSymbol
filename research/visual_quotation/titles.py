"""Tabulate title decisions after the first frozen assessment. Never export the private questions."""

from collections import Counter
import sys
from . import study as s, emit, result
from .study import c


def key(r):
    return r["cohort"], r["rank"], r["index"], r["view"]


def run(pin):
    start = c.start()
    rec, b = s.read("service", pin)
    e = c.read(s.path("emit"), b[str(s.path("emit"))])
    a = c.read(s.path("result"), b[str(s.path("result"))])
    records = {key(r): r for r in c.consume(emit.OUTPUT, e["files"]["answers"])}
    assert len(records) == 1024
    stats = {}
    for r in c.consume(result.GRADES, a["ledger"]):
        u = records.pop(key(r))
        assert u["pool"] == r["pool"]
        tag = "/".join([u["cohort"], u["pool"], r["language"], u["view"]])
        d = stats.setdefault(
            tag, dict(title=Counter(), failure_width=Counter(), costs=Counter())
        )
        v = u["openings"]["interval"]
        z = r["scores"]["interval"]
        d["title"][("right/" if z["right"] else "wrong/") + v["reason"]] += 1
        if not z["right"]:
            d["failure_width"][str(len(v["selected"]))] += 1
        m = d["costs"]
        m["requests"] += 1
        m["open"] += z["right"]
        m["full"] += z["correct"]
        m["given"] += r["hits"]["given"]
        m["saved_by_opening"] += r["hits"]["given"] and not z["correct"]
        m["lost_by_opening"] += z["correct"] and not r["hits"]["given"]
    assert (
        not records
        and len(stats) == 16
        and all(v["costs"]["requests"] == 64 for v in stats.values())
    )
    path = s.A / "titles.json"
    b = b | c.pins([s.R / "titles.py"])
    c.verify(b)
    print(
        c.save(
            path,
            dict(
                stage="titles",
                bindings=b,
                cost=c.cost(start),
                groups=stats,
                service=pin,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
