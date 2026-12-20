"""Reconstruct all decision marks before reading any new benchmark answers."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import sys
from zipfile import ZipFile

from . import free, readout
from research.visual_retention import selection
from .free import E, C, c, r, p, past, capture, prepare, TEST, EVERYDAY, PAGES


def read(task, arm, pin):
    if not pin:
        raise ValueError("Expected an external receipt")
    dest, home = free.paths(task, arm)
    meta = c.read(dest, pin)
    c.verify(meta["bindings"])
    files = capture.FILES if task == PAGES else past.FILES
    if task == TEST:
        files = (*files, readout.NAME)
    assert (
        meta["arm"] == arm and meta["task"] == task and set(meta["files"]) == set(files)
    )
    for name, value in meta["files"].items():
        c.check(home / name, value)
    return meta, home, files


def requests(task, records, cache=None):
    if task == PAGES:
        groups = r.plan(cache.turns)
        for i, group in enumerate(groups):
            yield [r.bind_row(records[x.i], cache.turns[x.i], x, i) for x in group]
    else:
        batches, key = (
            (free.batches, free.key) if task == TEST else (past.batches, past.key)
        )
        for i, (v, group) in enumerate(batches(records)):
            yield [key(x, v, i) for x in group]


def timing(task, meta, times):
    if len(times) != meta["batches"]:
        raise ValueError("Incomplete batch log")
    if task == PAGES:
        assert capture.summarize(times) == meta["throughput"]
    elif task == TEST:
        assert free.summary(times) == meta["summary"]
    else:
        assert past.summary(times) == meta["summary"]


def authenticate(task, arm, pin, refs, models, records, cache):
    meta, home, files = read(task, arm, pin)
    assert meta["bindings"] == refs and meta["weights"] == models[arm]["weights"]
    assert meta["gpu"]["base"] == models[arm]["gpu"]["base"]
    times = list(c.consume(home / files[1], meta["files"][files[1]]))
    timing(task, meta, times)
    rows = c.consume(home / files[0], meta["files"][files[0]])
    seen = set()
    addresses = []
    ident = set()
    stops = Counter()
    n = 0
    with ZipFile(home / files[2]) as z, ExitStack() as extra:
        if task == TEST:
            stream = extra.enter_context((home / readout.NAME).open("rb"))
        for j, (expected, t) in enumerate(
            zip(requests(task, records, cache), times, strict=True)
        ):
            lengths = []
            glyphs = 0
            for x in expected:
                row = next(rows)
                if x != {k: row[k] for k in x} or (x["id"], x["view"]) in ident:
                    raise ValueError("The reply is for a different or repeated input")
                ident.add((x["id"], x["view"]))
                addresses.append(x)
                out = r.replay(z, row, seen)
                if task == TEST:
                    readout.check(readout.restore(stream), out)
                length = len(out.feedback)
                if length > x["limit"] or (
                    out.stop not in c.STOP and length != x["limit"]
                ):
                    raise ValueError("Unexpected termination")
                lengths.append(length)
                glyphs += len(out.displayed.ink)
                stops[out.stop] += 1
                n += length
            assert (j, len(expected), sum(lengths), glyphs) == (
                t["batch"],
                t["n"],
                t["decisions"],
                t["glyphs"],
            )
            if task != PAGES:
                assert t["view"] == expected[0]["view"]
                assert t["prefix"] == sum(x["prompt"]["n"] for x in expected)
                assert t["padded"] == len(expected) * max(
                    x["prompt"]["n"] for x in expected
                )
        if task == TEST:
            assert stream.read(1) == b""
        assert len(seen) == len(z.namelist()) == meta["unique_packets"]
        assert set(z.namelist()) == {d + ".eqg" for d in seen}
    assert next(rows, None) is None
    if task == PAGES:
        order = r.order(r.plan(cache.turns))
        assert order == meta["order"]
        assert len(addresses) == meta["requests"] == 3271
    else:
        assert (
            len(addresses)
            == (
                len(records)
                if task == TEST
                else sum(bool(y) for row in records for y in row["views"].values())
            )
            == meta["n"]
        )
        order = c.digest(c.orjson.dumps(addresses, option=c.orjson.OPT_SORT_KEYS))
    return dict(
        calls=len(addresses), order=order, stops=stops, decisions=n, packets=len(seen)
    )


def seal(regular, fork, *pins):
    tick = c.start()
    out = E / "freeze.json"
    if out.exists():
        raise FileExistsError(out)
    by = dict(zip(free.EXPERIMENTS, pins, strict=True))
    refs, models, old, earlier = free.conditions(regular, fork)
    for (task, arm), pin in by.items():
        read(task, arm, pin)
    results = defaultdict(dict)
    releases = defaultdict(dict)
    additions = {}
    for task in free.FAMILIES:
        with ExitStack() as stack:
            cache = None
            if task == TEST:
                cache = stack.enter_context(
                    p.Cache(models["regular"]["inputs"], training=False)
                )
                records = cache.turns
            elif task == EVERYDAY:
                records, _ = selection.restore(earlier["src"])
            else:
                records = c.roster(old["panel"])
                cache = stack.enter_context(prepare.Planes("panel", old["planes"]))
            for (kind, arm), pin in by.items():
                if task != kind:
                    continue
                got = authenticate(task, arm, pin, refs, models, records, cache)
                results[task][arm] = got
                releases[task][arm] = pin
                additions[str(free.paths(task, arm)[0])] = pin
                print("replayed", task, arm, got, flush=True)
        assert len({x["order"] for x in results[task].values()}) == 1
    for task, base in [(PAGES, old), (EVERYDAY, earlier)]:
        assert results[task]["regular"]["order"] == base["replay"]["predict"]["order"]
    for (task, arm), pin in by.items():
        read(task, arm, pin)
    refs.update({**additions, **c.pins([C / "closure.py"])})
    c.verify(refs)
    total = sum(x["calls"] for d in results.values() for x in d.values())
    print(
        "sealed",
        c.save(
            out,
            dict(
                bindings=refs,
                weights={k: m["weights"] for k, m in models.items()},
                regular=regular,
                fork=fork,
                inputs=models["regular"]["inputs"],
                replay=results,
                releases=releases,
                calls=total,
                cost=c.cost(tick),
            ),
        ),
        total,
        flush=True,
    )


def closed(pin):
    if not pin:
        raise ValueError("An externally supplied complete freeze is required")
    meta = c.read(E / "freeze.json", pin)
    c.verify(meta["bindings"])
    refs, models, _, _ = free.conditions(meta["regular"], meta["fork"])
    assert {k: x["weights"] for k, x in models.items()} == meta["weights"]
    assert meta["inputs"] == models["regular"]["inputs"]
    assert {(t, arm) for t, d in meta["releases"].items() for arm in d} == set(
        free.EXPERIMENTS
    )
    assert all(meta["bindings"][k] == v for k, v in refs.items())
    n = 0
    for task, arm in free.EXPERIMENTS:
        h = meta["releases"][task][arm]
        assert meta["bindings"][str(free.paths(task, arm)[0])] == h
        x, _, _ = read(task, arm, h)
        assert x["weights"] == meta["weights"][arm] and x["bindings"] == refs
        assert meta["replay"][task][arm]["calls"] == x.get("requests", x.get("n"))
        n += meta["replay"][task][arm]["calls"]
    assert n == meta["calls"]
    return meta


def records(meta, task, arm):
    h = meta["releases"][task][arm]
    x, home, files = read(task, arm, h)
    return c.consume(home / files[0], x["files"][files[0]])


if __name__ == "__main__":
    seal(*sys.argv[1:])
