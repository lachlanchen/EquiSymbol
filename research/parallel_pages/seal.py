"""Authenticate inputs and every output from all arms before opening keys."""

from collections import Counter
from time import perf_counter
import sys
from zipfile import ZipFile

from research.visual_dialogue import common as c, responses
from research.ink_prediction import emit
from . import study as s, project, write


def closed(pin):
    reading = s.read("write", pin)
    data = s.read("data", reading["inputs"])
    assert data["articles"] >= 48 and data["cases"] == data["articles"] * 24
    plane, ink = write.verified(reading["confirm"])
    assert reading["weights"] == dict(
        original=None, ink=ink["weights"], plane=plane["weights"]
    )
    assert set(reading["reports"]) == set(s.ARMS)
    for arm, rec in reading["reports"].items():
        assert rec["cases"] == data["cases"]
        assert rec["stamp"] == write.stamp(arm, reading["bindings"])
    return reading, data


def walk(cache, arm, report, *, pixels):
    parts = report["parts"]
    offsets = range(0, len(cache.seq), emit.PART)
    for offset, meta in zip(offsets, parts, strict=True):
        batch = cache.seq[offset : offset + emit.PART]
        emit.validate(meta, batch, offset, report["stamp"])
        folder = write.directory(arm, offset)
        if meta != c.read(folder / "part.json"):
            raise ValueError("Manifest changed")
        decision = c.consume(folder / emit.ITEMS, meta["files"][emit.ITEMS])
        path = c.check(folder / emit.PACKETS, meta["files"][emit.PACKETS])
        seen = set()
        with ZipFile(path) as packets:
            expected = (
                emit.address(cache.turns[q.i], q, j)
                for j, group in enumerate(batch, offset)
                for q in group
            )
            for addr, rec in zip(expected, decision, strict=True):
                if any(rec[k] != v for k, v in addr.items()):
                    raise ValueError("Mismatched response")
                if pixels:
                    responses.replay(packets, rec, seen)
                yield rec
            if pixels and (
                len(packets.namelist()) != len(seen)
                or len(seen) != meta["assets"]
                or set(packets.namelist()) != {x + ".eqg" for x in seen}
            ):
                raise ValueError("Unexpected or duplicate packet")


def count(rows, n):
    pool = {(i, k) for i in range(n) for k in s.ROUTES}
    steps = marks = 0
    ends = Counter()
    for row in rows:
        pool.remove((row["row"], row["view"]))
        r = row["record"]
        ends[r["stop"]] += 1
        steps += len(r["feedback"])
        marks += r["size"]
    if pool:
        raise ValueError("Some questions did not return")
    return dict(stops=ends, decisions=steps, glyphs=marks, cases=sum(ends.values()))


def main(pin):
    start = s.begin("sealed")
    reading, data = closed(pin)
    bound = reading["bindings"] | s.bind(s.path("write"), s.R / "seal.py")
    out = {}
    with project.Cache(data) as cache:
        for arm in s.ARMS:
            t = perf_counter()
            rows = walk(cache, arm, reading["reports"][arm], pixels=True)
            out[arm] = count(rows, data["questions"])
            print(arm, out[arm], round(perf_counter() - t, 3), flush=True)
    s.publish(
        "sealed",
        start,
        bound,
        write=pin,
        inputs=reading["inputs"],
        articles=data["articles"],
        verified=out,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
