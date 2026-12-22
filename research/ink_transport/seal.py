"""Check all addresses, schedules, pixels, delimiters and stops before marking."""

from contextlib import ExitStack
import sys
from zipfile import ZipFile

from research.visual_dialogue import common as c, responses
from research.ink_prediction import audit, emit, study as old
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


def closures(pins):
    out = {}
    for arm, p in zip(s.FITS, pins, strict=True):
        row = s.read("write-" + arm, p)
        if row["stamp"] != write.stamp(arm, row["bindings"]) or row["arm"] != arm:
            raise ValueError("Different reading method")
        training = s.read("fit", row["fit"])
        if (
            s.read("replay", row["replay"])["fit"] != row["fit"]
            or training["models"][arm]["file"] != row["weight"]
        ):
            raise ValueError("Wrong weights")
        if out and any(
            row[k] != out[s.FITS[0]][k]
            for k in ("fit", "replay", "sources", "bindings")
        ):
            raise ValueError("Different exposure")
        out[arm] = row
    return out


def records(manifest, pictures):
    with ExitStack() as stack:
        cache = emit.stages(manifest[s.FITS[0]]["sources"], stack)
        for task in emit.STUDIES:
            for arm, report in manifest.items():
                yield task, arm, walk(cache[task], task, report, pictures)


def main(odds, state, prior):
    start = s.begin("sealed")
    pins = [odds, state]
    manifest = closures(pins)
    sealed = old.read("sealed", prior)
    if sealed["inputs"] != manifest[s.FITS[0]]["sources"] or sealed["cases"] != 53084:
        raise ValueError("Different initial panel")
    baseline = audit.arms(sealed["emissions"])
    scope = manifest[s.FITS[0]]["bindings"] | s.bind(
        s.path("write-odds"),
        s.path("write-state"),
        old.path("sealed"),
        s.R / "seal.py",
        old.R / "audit.py",
    )
    out = {t: {} for t in emit.STUDIES}
    for task, arm, entries in records(manifest, True):
        ref = manifest[arm]["reports"][task]
        for oldarm, record in baseline.items():
            if record["reports"][task]["schedule"] != ref["schedule"]:
                raise ValueError("Different prior schedule " + oldarm)
        out[task][arm] = audit.summary(entries, task)
        print(task, arm, out[task][arm], flush=True)
    n = sum(t["cases"] for m in out.values() for t in m.values())
    if n != 26542:
        raise ValueError("Incomplete generation")
    s.publish(
        "sealed",
        start,
        scope,
        emissions=pins,
        prior=prior,
        cases=n,
        verified=out,
        fit=manifest[s.FITS[0]]["fit"],
        sources=sealed["inputs"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
