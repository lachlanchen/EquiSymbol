"""Authenticate inputs and every output from all arms before opening keys."""

from collections import Counter
import sys
from zipfile import ZipFile

from research.visual_dialogue import common as c, responses
from research.ink_prediction import emit
from . import study as s, project, write


def walk(cache, report, *, pixels):
    parts = report["parts"]
    offsets = range(0, len(cache.seq), emit.PART)
    for offset, meta in zip(offsets, parts, strict=True):
        batch = cache.seq[offset : offset + emit.PART]
        emit.validate(meta, batch, offset, report["stamp"])
        folder = write.directory(offset)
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


def read(pin):
    reading = s.read("write", pin)
    data = s.read("data", reading["inputs"])
    report = reading["report"]
    assert (
        report["stamp"] == write.stamp(reading["bindings"])
        and data["cases"] == report["cases"]
    )
    return reading, data


def main(pin):
    t = s.begin("sealed")
    check = s.read("replay", pin)
    reading, data = read(check["write"])
    bound = check["bindings"] | s.bind(s.path("replay"), s.R / "seal.py")
    with project.Cache(data) as cache:
        expected = {(i, k) for i, r in enumerate(cache.turns) for k in r["variants"]}
        assert len(expected) == data["cases"]
        stops = Counter()
        for output in walk(cache, reading["report"], pixels=True):
            expected.remove((output["row"], output["view"]))
            stops[output["record"]["stop"]] += 1
        assert not expected and check["matched"] == 6 * len(s.SUBJECTS)
    s.publish(
        "sealed",
        t,
        bound,
        inputs=reading["inputs"],
        write=check["write"],
        replay=pin,
        cases=data["cases"],
        stops=stops,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
