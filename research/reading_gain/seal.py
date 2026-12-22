"""Check all addresses, schedules, pixels, delimiters and stops before marking."""

from contextlib import ExitStack
import sys
from zipfile import ZipFile

from research.visual_dialogue import common as c, responses
from research.ink_prediction import audit, emit, study as old
from research.ink_transport import study as medium, seal as transfer
from . import write, study as s


def walk(cache, task, record, pictures):
    report = record["reports"][task]
    seq = emit.schedule(cache, task)
    if (report["schedule"], report["cases"], report["groups"]) != (
        responses.order(seq),
        sum(map(len, seq)),
        len(seq),
    ):
        raise ValueError("Batch schedule mismatch")
    for i, part in zip(range(0, len(seq), emit.PART), report["chunks"], strict=True):
        folder = write.root(record["arm"], task, i)
        if c.read(folder / "part.json") != part:
            raise ValueError("Altered batch")
        batch = seq[i : i + emit.PART]
        emit.validate(part, batch, i, record["stamp"])
        observed = c.consume(folder / emit.ITEMS, part["files"][emit.ITEMS])
        pixels = c.check(folder / emit.PACKETS, part["files"][emit.PACKETS])
        expected = (
            emit.address(cache.turns[r.i], r, j)
            for j, g in enumerate(batch, i)
            for r in g
        )
        seen = set()
        with ZipFile(pixels) as z:
            for req, row in zip(expected, observed, strict=True):
                if any(row[k] != v for k, v in req.items()):
                    raise ValueError("Incompatible input")
                if pictures:
                    responses.replay(z, row, seen)
                yield row
            if pictures and (
                len(z.namelist()) != len(seen)
                or len(seen) != part["assets"]
                or set(z.namelist()) != {k + ".eqg" for k in seen}
            ):
                raise ValueError("Missing or unused packet")


def closed(pin):
    row = s.read("write", pin)
    if row["arm"] != "gain" or row["stamp"] != write.stamp("gain", row["bindings"]):
        raise ValueError("Different receipt")
    fit = s.read("fit", row["fit"])
    if (
        s.read("replay", row["replay"])["fit"] != row["fit"]
        or row["weight"] != fit["weights"]
    ):
        raise ValueError("Different trained model")
    c.check(s.FILE, row["weight"])
    return row


def controls(row, prior):
    transport = medium.read("sealed", prior)
    ink = old.read("sealed", transport["prior"])
    if not (
        row["sources"] == transport["sources"] == ink["inputs"]
        and transport["cases"] == 26542
        and ink["cases"] == 53084
    ):
        raise ValueError("Need all previous outcomes and matching input sources")
    baseline = audit.arms(ink["emissions"])
    delta = transfer.closures(transport["emissions"])
    return {
        arm: raw
        for arm, raw in (baseline | delta).items()
        if arm in ("original", "ink", "state")
    }


def main(pin, prior):
    start = s.begin("sealed")
    gen = closed(pin)
    baseline = controls(gen, prior)
    assert set(baseline) == {"original", "ink", "state"}
    scope = gen["bindings"] | s.bind(
        s.path("write"),
        old.path("sealed"),
        medium.path("sealed"),
        s.R / "seal.py",
        old.R / "audit.py",
        medium.R / "seal.py",
    )
    out = {}
    with ExitStack() as stack:
        cache = emit.stages(gen["sources"], stack)
        for task in emit.STUDIES:
            schedule = gen["reports"][task]["schedule"]
            for arm, record in baseline.items():
                if record["reports"][task]["schedule"] != schedule:
                    raise ValueError("Schedule change " + arm)
            out[task] = audit.summary(walk(cache[task], task, gen, True), task)
            print(task, out[task], flush=True)
    n = sum(x["cases"] for x in out.values())
    if n != 13271:
        raise ValueError("Missing presentations")
    s.publish(
        "sealed",
        start,
        scope,
        write=pin,
        prior=prior,
        cases=n,
        verified=out,
        fit=gen["fit"],
        sources=gen["sources"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
