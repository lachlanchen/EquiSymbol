"""Close the new generated replies, their decisions, glyphs and feedback before scoring."""

from contextlib import ExitStack
from collections import Counter
from math import isfinite
import sys
from research.ink_prediction import emit, audit, study as old
from research.reading_rotation import seal as archive, study as rot, write as stock
from . import write, study as s


def checked(pin):
    run = s.read("write", pin)
    assert (
        run["arm"] == "ordered"
        and stock.stamp("ordered", run["bindings"]) == run["stamp"]
    )
    check = s.read("replay", run["replay"])
    assert check["passed"] and check["fit"] == run["fit"]
    return run


def walk(cache, task, run, physical):
    """Original score keys line and token denote ordered and inventory here."""
    for row in archive.walk(cache, task, run, physical, source=write.root):
        p = row["gate"]
        assert (
            set(p) == {"line", "token", "plane"}
            and isfinite(p["line"])
            and isfinite(p["token"])
        )
        assert p["plane"] is (p["line"] > 0.5)
        yield row


def main(pin, prior):
    t = s.begin("sealed")
    run = checked(pin)
    prev = rot.read("sealed", prior)
    assert prev["sources"] == run["sources"]
    plane = rot.read("write-plane", prev["emissions"]["plane"])
    assert plane["fit"] == s.read("fit", run["fit"])["plane"]
    bound = run["bindings"] | s.bind(
        s.path("write"),
        rot.path("sealed"),
        s.R / "seal.py",
        rot.path("write-plane"),
        rot.R / "seal.py",
        old.R / "audit.py",
    )
    summaries = {}
    with ExitStack() as stack:
        caches = emit.stages(run["sources"], stack)
        for task in emit.STUDIES:
            assert (
                plane["reports"][task]["schedule"] == run["reports"][task]["schedule"]
            )
            rows = list(walk(caches[task], task, run, True))
            gates = Counter(
                (r["view"] + ("/plane" if r["gate"]["plane"] else "/base"))
                for r in rows
            )
            summaries[task] = dict(audit.summary(rows, task), decisions=gates)
            print(task, len(rows), flush=True)
    assert sum(r["cases"] for r in summaries.values()) == 13271
    s.publish(
        "sealed",
        t,
        bound,
        write=pin,
        prior=prior,
        sources=run["sources"],
        fit=run["fit"],
        verified=summaries,
        cases=13271,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
