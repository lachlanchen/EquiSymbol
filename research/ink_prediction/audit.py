"""Require every source, glyph packet, action, step and stop before scoring."""

from collections import Counter
from contextlib import ExitStack
import sys
from zipfile import ZipFile
from research.visual_dialogue import common as c, responses
from . import study as s, emit, fit


def arms(pins):
    result = {}
    methods = []
    for name, pin in zip(s.ARMS, pins, strict=True):
        record = s.read("emit-" + name, pin)
        method = record["bindings"]
        if record["arm"] != name or record["stamp"] != c.digest(
            c.orjson.dumps([name, method], option=c.orjson.OPT_SORT_KEYS)
        ):
            raise ValueError("Mismatch between inference records")
        if name != "original":
            path = s.path("fit-" + name)
            run = c.read(path, method[str(path)])
            c.check(fit.trained(name), run["weights"])
            c.check(s.A / ("fit-" + name + ".jsonl.gz"), run["ledger"])
            if record["weight_sha256"] != run["weights"]:
                raise ValueError("Different weights")
        elif record["weight_sha256"] is not None:
            raise ValueError("Unexpected update in the control")
        methods.append(method)
        result[name] = record
    if (
        any(r != methods[0] for r in methods)
        or len({d["sources"] for d in result.values()}) != 1
    ):
        raise ValueError("Models were run under different conditions")
    return result


def walk(cache, task, seal, *, pictures):
    seq = emit.schedule(cache, task)
    summary = seal["reports"][task]
    n = sum(map(len, seq))
    assert (summary["schedule"], summary["groups"], summary["cases"]) == (
        responses.order(seq),
        len(seq),
        n,
    )
    for i, rec in zip(range(0, len(seq), emit.PART), summary["chunks"], strict=True):
        batch = seq[i : i + emit.PART]
        folder = emit.directory(seal["arm"], task, i)
        assert c.read(folder / "part.json") == rec
        emit.validate(rec, batch, i, seal["stamp"])
        pixels = c.check(folder / emit.PACKETS, rec["files"][emit.PACKETS])
        answers = c.consume(folder / emit.ITEMS, rec["files"][emit.ITEMS])
        expected = (
            emit.address(cache.turns[req.i], req, idx)
            for idx, group in enumerate(batch, i)
            for req in group
        )
        seen = set()
        with ZipFile(pixels) as z:
            for case, row in zip(expected, answers, strict=True):
                if any(row[k] != v for k, v in case.items()):
                    raise ValueError("Source mismatch")
                if pictures:
                    responses.replay(z, row, seen)
                yield row
            if pictures:
                assert len(z.namelist()) == len(seen) == rec["assets"]
                assert {k + ".eqg" for k in seen} == set(z.namelist())


def records(pins, *, pictures):
    manifest = arms(pins)
    source = manifest["original"]["sources"]
    with ExitStack() as stack:
        cache = emit.stages(source, stack)
        for task in emit.STUDIES:
            for arm, seal in manifest.items():
                yield task, arm, walk(cache[task], task, seal, pictures=pictures)


def summary(rows, task):
    counts = Counter()
    ids = set()
    for r in rows:
        key = (r["row"], r["view"])
        assert key not in ids
        ids.add(key)
        counts["cases"] += 1
        counts["steps"] += len(r["record"]["feedback"])
        counts["tiles"] += r["record"]["shapes"]
        counts[r["record"]["stop"]] += 1
    if task == emit.SCENES:
        assert ids == {(i, v) for i in range(s.N) for v in s.MODES}
    elif len(ids) != s.PREVIOUS:
        raise ValueError("Incomplete earlier panel")
    return counts


def verify_cache(pins):
    """Bind the 256 activation files without duplicating the private states."""
    spec = s.read(
        "fit-answer",
        s.read("emit-answer", pins[1])["bindings"][str(s.path("fit-answer"))],
    )
    release = s.read("prefix", spec["prefix"])
    assert len(release["blocks"]) == 256
    blocks = 0
    for i, item in enumerate(release["blocks"]):
        entry = item["block"]
        assert entry["first"] == i * 8 and entry["steps"] == 8
        blocks += entry["bytes"]
    assert release["bytes"] == blocks
    return dict(
        blocks=len(release["blocks"]),
        bytes=blocks,
        prefix=spec["prefix"],
        verification="Every block hashed by each of the three fits before reading its tensors.",
    )


def main(*pins):
    start = s.begin("sealed", cuda=False)
    info = arms(pins)
    bound = info["original"]["bindings"] | c.pins([s.R / "audit.py"])
    for key, pin in zip(s.ARMS, pins, strict=True):
        bound[str(s.path("emit-" + key))] = pin
    mark = {task: {} for task in emit.STUDIES}
    for task, arm, rows in records(pins, pictures=True):
        mark[task][arm] = summary(rows, task)
        print(
            task,
            arm,
            mark[task][arm]["cases"],
            round(c.cost(start)["wall_s"], 2),
            flush=True,
        )
    total = sum(q["cases"] for data in mark.values() for q in data.values())
    assert total == len(s.ARMS) * (2 * s.N + s.PREVIOUS) == 53084
    s.publish(
        "sealed",
        start,
        bound,
        emissions=list(pins),
        replay=mark,
        cases=total,
        cache=verify_cache(pins),
        inputs=info["original"]["sources"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
