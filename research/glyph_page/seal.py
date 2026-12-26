"""Close every output and independently recreate inputs before scoring."""

from collections import Counter
import sys
from zipfile import ZipFile
from research.ink_prediction import emit
from research.question_contrast.project import processor
from research.visual_dialogue import common as c, responses
from . import study as s, write


def check_view(record, view, requests):
    info = record["replies"][view]
    groups = write.original.batches(requests)
    emit.validate(info, groups, 0, write.stamp(record["source"], view))
    frame = record["frames"][view]
    for k, value in write.fingerprints(None, requests, groups).items():
        assert frame[k] == value
    for k in ("questions",) if view == "strip" else ("questions", "positions", "ids"):
        assert frame[k] == record["frames"]["complete"][k]
    seen = set()
    root = s.WRITING / view
    checks = info["files"]
    seq = iter(c.consume(root / emit.ITEMS, checks[emit.ITEMS]))
    records = {}
    with ZipFile(c.check(root / emit.PACKETS, checks[emit.PACKETS])) as z:
        for j, group in enumerate(groups):
            for call in group:
                row = next(seq)
                assert emit.address(requests.turns[call.i], call, j) == {
                    k: v
                    for k, v in row.items()
                    if k not in ("record", "marks", "packet")
                }
                responses.replay(z, row, seen)
                assert row["id"] not in records
                records[row["id"]] = row["record"]
        assert len(records) == 640 and next(seq, None) is None
        assert {h + ".eqg" for h in seen} == set(z.namelist())
        assert len(seen) == info["assets"] == len(z.infolist())
    return records


def claims(record):
    ledger = {}
    assert set(record["frames"]) == set(record["replies"]) == set(write.VIEWS)
    with write.bundle(record["source"]) as (archive, cache):
        proc = processor()
        for v in write.VIEWS:
            items = write.Requests(v, archive, cache, proc)
            ledger[v] = check_view(record, v, items)
            del items
            print("confirmed", v, len(ledger[v]), flush=True)
    keys = set(ledger["complete"])
    assert all(set(q) == keys for q in ledger.values())
    return ledger


def totals(ledger):
    return {
        v: dict(Counter(r["stop"] for r in data.values())) for v, data in ledger.items()
    }


def main(pin):
    t = s.begin("sealed")
    record = s.read("write", pin)
    bindings = record["bindings"] | s.bind(s.path("write"), s.R / "seal.py")
    data = claims(record)
    assert sum(map(len, data.values())) == 2560
    s.publish(
        "sealed",
        t,
        bindings,
        write=pin,
        source=record["source"],
        cases=2560,
        stops=totals(data),
        answers=write.digest(data),
        passed=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
