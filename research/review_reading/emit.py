"""Free visual readings at frozen weights. No test reference access."""

from collections import Counter
from zipfile import ZipFile
import sys

from research.turn_memory.emit import Payloads
from . import study as s, sources, inference as use
from .study import c


def observations(source, reader, meta, threshold, save, checks, counts, clock):
    rows = list(s.entries(source, s.SOURCE))
    with ZipFile(s.file(source, s.PICS)) as z:
        for i, request in enumerate(sources.requests(rows), 1):
            view = request["view"]
            if view == "type":
                page = rows[request["source"]]["page"]
                question = rows[request["i"]]["query"]
            else:
                page = s.blob(z, request["page"])
                question = s.blob(z, request["question"])

            def audit(a, p, m, tag=request["domain"] + "-" + view):
                checks.check(tag, a, p, m)

            item = use.one(reader, page, question, save, audit=audit)
            use.with_decisions(item, meta, threshold)
            clock[view] += item["seconds"]
            counts[view] += 1
            for k, v in item.get("parts", {}).items():
                clock["stage_" + k] += v
            yield dict(**request, **item)
            if i % 256 == 0:
                print(i, round(sum(clock[x] for x in s.VIEWS), 2), flush=True)
    assert all(counts[k] == source["n"] for k in s.VIEWS)


def main(arm, pin):
    t, b = s.begin(
        arm + "-answers",
        s.ROOT / "emit.py",
        s.ROOT / "sources.py",
        s.path("sources"),
        gpu=True,
    )
    source = s.read("sources", pin)
    ref = s.read("calibrate-" + arm, source["calibration"][arm])
    checkpoint = s.read("review", ref["fit"])
    b.update(c.pins([s.path("review"), s.path("calibrate-" + arm)]))
    board = s.energy.energy()
    reader, meta, links = use.model(checkpoint, arm)
    assert meta["reader"] == ref["reader"] and meta["legacy"] == ref["legacy"]
    threshold = ref["tuned"]["threshold"]
    b.update(links)
    ledger = arm + "-answers.jsonl.gz"
    tape = arm + "-answers.zip"
    checks = use.Recount()
    counts = Counter()
    clock = Counter()
    with ZipFile(s.WORK / tape, "x", allowZip64=True) as z:
        save = Payloads(z)
        log = c.rows(
            s.WORK / ledger,
            observations(source, reader, meta, threshold, save, checks, counts, clock),
        )
    assert checks.scored > source["n"] and len(checks.whole) == len(s.VIEWS) * len(
        s.DOMAINS
    )
    s.finish(
        arm + "-answers",
        t,
        b,
        board=board,
        arm=arm,
        source=pin,
        threshold=threshold,
        **meta,
        files={ledger: log, tape: c.sha(s.WORK / tape)},
        counts=counts,
        seconds=clock,
        audit=checks.facts(),
        unique=len(save.seen),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
