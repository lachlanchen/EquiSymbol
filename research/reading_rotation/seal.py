"""Check all addresses, schedules, pixels, delimiters and stops before marking."""

from contextlib import ExitStack
import sys
from zipfile import ZipFile

from research.visual_dialogue import common as c, responses
from research.ink_prediction import audit, emit, study as old
from research.ink_transport import study as medium
from research.reading_gain import seal as gs, study as sg
from . import write, study as s


def walk(cache, task, record, pictures, *, source=write.root):
    report = record["reports"][task]
    seq = emit.schedule(cache, task)
    if (report["schedule"], report["cases"], report["groups"]) != (
        responses.order(seq),
        sum(map(len, seq)),
        len(seq),
    ):
        raise ValueError("Batch schedule mismatch")
    for i, part in zip(range(0, len(seq), emit.PART), report["chunks"], strict=True):
        folder = source(record["arm"], task, i)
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


def closed(pins):
    if set(pins) != set(s.ARMS):
        raise ValueError("Need both generations")
    result = {}
    for arm in s.ARMS:
        rec = s.read("write-" + arm, pins[arm])
        if rec["arm"] != arm or rec["stamp"] != write.stamp(arm, rec["bindings"]):
            raise ValueError("Mismatched reader")
        fit = s.read("fit-" + arm, rec["fit"])
        replay = s.read("replay-" + arm, rec["replay"])
        assert replay["fit"] == rec["fit"] and replay["passed"]
        assert fit["arm"] == arm and fit["weights"] == rec["weight"]
        c.check(s.trained(arm), rec["weight"])
        result[arm] = rec
    assert len({x["sources"] for x in result.values()}) == 1
    return result


def main(plane, tile, prior):
    start = s.begin("sealed")
    pins = {"plane": plane, "tile": tile}
    gen = closed(pins)
    prev = sg.read("sealed", prior)
    control = gs.closed(prev["write"])
    assert (
        prev["cases"] == 13271
        and prev["sources"] == control["sources"] == gen["plane"]["sources"]
    )
    bases = gs.controls(control, prev["prior"])
    assert set(bases) == {"original", "ink", "state"}
    bindings = s.bind(
        s.R / "seal.py",
        old.path("sealed"),
        medium.path("sealed"),
        sg.path("sealed"),
        sg.R / "seal.py",
        old.R / "audit.py",
        medium.R / "seal.py",
        *(s.path("write-" + arm) for arm in s.ARMS),
    )
    for arm in s.ARMS:
        bindings |= gen[arm]["bindings"]
    summary = {arm: {} for arm in s.ARMS}
    with ExitStack() as stack:
        caches = emit.stages(prev["sources"], stack)
        for task in emit.STUDIES:
            schedule = control["reports"][task]["schedule"]
            if any(
                x["reports"][task]["schedule"] != schedule
                for x in [*bases.values(), *gen.values()]
            ):
                raise ValueError("Different question order")
            for arm, rec in gen.items():
                q = summary[arm][task] = audit.summary(
                    walk(caches[task], task, rec, True), task
                )
                print(arm, task, q["cases"], flush=True)
    assert all(
        sum(row["cases"] for row in a.values()) == 13271 for a in summary.values()
    )
    s.publish(
        "sealed",
        start,
        bindings,
        emissions=pins,
        prior=prior,
        added=26542,
        verified=summary,
        fit={k: v["fit"] for k, v in gen.items()},
        sources=prev["sources"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
