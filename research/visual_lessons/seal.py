"""Independent physical check before unsealing either of the two answer tables."""

from collections import Counter, defaultdict
from statistics import median
from zipfile import ZipFile
import sys

from equisymbol.visual_dialogue import exchange, ink, reading, shared_reader
from research.visual_dialogue import common as c, responses
from . import study as s, prepare, emit

STAGE = "sealed"


def verify_inputs(table):
    for key in s.CASES:
        for x in table[key]:
            assert ink.visual_hash(ink.photo(prepare.picture(x))) == x["rgb"]
            assert c.identity(x["question"]) == x["identity"]
            asked = reading.take(x["question"] + shared_reader.SUFFIX)
            if ink.visual_hash(asked.picture()) != x["printed"]:
                raise ValueError("Changed printed request")


def replay(table, key, rec, stamp, pixels):
    emit.verify(rec, key, table, stamp)
    arm, task, view, j = key
    inbox = table[task]
    folder = emit.part(key)
    assert c.read(folder / "chunk.json") == rec
    seen = set()
    count = 0
    elapsed = 0.0
    lengths = 0
    with ZipFile(folder / emit.PACKETS) as z:
        items = c.consume(folder / emit.ITEMS, rec["files"][emit.ITEMS])
        for x, row in zip(inbox[j : j + emit.N], items, strict=True):
            info = emit.address(key, x, inbox)
            if any(row[k] != v for k, v in info.items()):
                raise ValueError("A role or its source changed")
            assert row["elapsed"] > 0 and row["prompt"] > 0 and row["glyphs"] >= 0
            if pixels:
                obj = responses.replay(z, row, seen)
                if (
                    c.digest(exchange.preview(obj.raw)) != row["marks_png"]
                    or c.digest(exchange.preview(obj.displayed.ink))
                    != row["answer_png"]
                ):
                    raise ValueError("Changed answer pixels")
            count += 1
            lengths += len(row["record"]["feedback"])
            elapsed += row["elapsed"]
            yield row
        if pixels:
            assert len(seen) == len(z.namelist()) == rec["packets"]
            assert {x + ".eqg" for x in seen} == set(z.namelist())
    assert (
        count == rec["count"] and elapsed == rec["read_s"] and lengths == rec["actions"]
    )


def joined(digest, *, pixels):
    release = s.read("emit", digest)
    stamp = release["state"]
    assert stamp["weights"] == emit.setup(stamp["source"], stamp["fit"], stamp["power"])
    _, roster = prepare.read(stamp["source"])
    if pixels:
        verify_inputs(roster)
    expected = {(t, a, v, i) for t, a, v in s.jobs() for i in range(len(roster[t]))}
    assert len(expected) == s.ALL == release["cases"]
    for counter, (key, part) in enumerate(
        zip(emit.plan(roster), release["chunks"], strict=True)
    ):
        for row in replay(roster, key, part, stamp, pixels):
            request = row["task"], row["arm"], row["view"], row["index"]
            expected.remove(request)
            yield row
        if pixels and counter % 16 == 0:
            print("remaining", len(expected), flush=True)
    assert not expected


def main(pin):
    tick = s.enter(STAGE)
    bound = s.bind(
        s.path("emit"),
        s.R / "seal.py",
        s.R / "emit.py",
        s.R / "prepare.py",
        c.R / "responses.py",
    )
    counts = Counter()
    timings = defaultdict(list)
    for row in joined(pin, pixels=True):
        label = "/".join([row["task"], row["arm"], row["view"]])
        timings[label].append(row["elapsed"])
        counts["calls"] += 1
        counts["decisions"] += len(row["record"]["feedback"])
        counts["marks"] += row["record"]["shapes"]
    summary = {
        k: dict(n=len(x), total_s=sum(x), median_s=median(x))
        for k, x in timings.items()
    }
    assert counts["calls"] == s.ALL
    s.publish(STAGE, tick, bound, emissions=pin, verified=counts, timing=summary)


if __name__ == "__main__":
    main(*sys.argv[1:])
