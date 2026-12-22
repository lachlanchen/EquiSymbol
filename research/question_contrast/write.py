"""Write one reply from each frozen visual reader. No test reference access."""

from contextlib import nullcontext
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from equisymbol.visual_dialogue import (
    reading_gain as g,
    ink_writer,
    ink,
    surface,
    positioned,
)
from research.visual_dialogue import common as c, responses as storage
from . import engine as e, study as s

RAW = "actions.jsonl.gz"
GALLERY = "packets.zip"
BEAT = 64


def schedule(questions, mode):
    if mode not in s.MODES:
        raise ValueError(mode)
    offered = []
    rejected = []
    for i, q in enumerate(questions):
        if mode not in q["variants"]:
            continue
        row = q["variants"][mode]
        if "error" in row:
            rejected.append(i)
        else:
            n = len(row["ids"])
            if not 0 < n <= storage.MAX_POSITIONS:
                raise ValueError("Question length")
            offered.append(storage.Call(i, mode, s.HORIZON, n))
    batches = []
    group = []
    for u in sorted(offered, key=lambda x: x.n):
        if (
            len(group) == storage.SLOTS
            or u.n * (len(group) + 1) > storage.MAX_POSITIONS
        ):
            batches.append(tuple(group))
            group = []
        group.append(u)
    if group:
        batches.append(tuple(group))
    if not batches:
        raise ValueError("No valid requests for this view")
    return batches, rejected


def display(reply):
    if not reply.complete:
        return dict(status="cap" if reply.stop == "cap" else "invalid")
    if not reply.text.strip():
        return dict(status="empty")
    try:
        page, stats = positioned.shape(reply.text)
    except positioned.s.UnavailableOutline:
        return dict(status="unknown_glyph")
    except ValueError:
        return dict(status="invalid_display")
    return dict(
        status="complete",
        page=ink.visual_hash(page.image()),
        stream=page.fingerprint,
        clusters=stats["clusters"],
        joins=stats["joins"],
        rtl=stats["rtl"],
    )


def address(dataset, r, number):
    item = dataset[r.i]
    slide = item["variants"][r.key]
    return dict(
        request=item["key"],
        view=r.key,
        row=r.i,
        batch=number,
        source=item["source"],
        question=item["sha"],
        limit=r.limit,
        actual=[p["rgb"] for p in slide["planes"]],
        prompt=c.digest(c.orjson.dumps(slide, option=c.orjson.OPT_SORT_KEYS)),
    )


def material(net, cache, group, number, z, seen):
    queries = cache.prompts([cache.turns[r.i]["variants"][r.key] for r in group])
    if any(len(a.ids) != b.n for a, b in zip(queries, group, strict=True)):
        raise ValueError("Altered view")
    replies = ink_writer.write(net, queries, None, limit=s.HORIZON)
    rows = []
    for r, answer in zip(group, replies, strict=True):
        record = storage.archive(z, seen, answer)
        rows.append(
            address(cache.turns, r, number) | record | dict(display=display(answer))
        )
    return rows


def save(directory, net, cache, batches, at, tag):
    before = perf_counter()
    rows = []
    images = set()
    times = []
    with ZipFile(directory / GALLERY, "x") as z:
        for number, batch in enumerate(batches, at):
            t = perf_counter()
            rows.extend(material(net, cache, batch, number, z, images))
            times.append(perf_counter() - t)
    files = {RAW: c.rows(directory / RAW, rows), GALLERY: c.sha(directory / GALLERY)}
    return dict(
        first=at,
        batches=len(times),
        batch_s=times,
        schedule=storage.order(batches),
        files=files,
        packets=len(images),
        calls=len(rows),
        wall_s=perf_counter() - before,
        names=Counter(r["display"]["status"] for r in rows),
        tag=tag,
    )


def validate(meta, batches, i, tag):
    if not (
        meta["tag"] == tag
        and meta["first"] == i
        and meta["batches"] == len(batches) == len(meta["batch_s"])
        and meta["schedule"] == storage.order(batches)
        and meta["calls"] == sum(map(len, batches))
        and set(meta["files"]) == {RAW, GALLERY}
    ):
        raise ValueError("Incompatible block")


def signature(bindings):
    return c.digest(c.orjson.dumps(bindings, option=c.orjson.OPT_SORT_KEYS))


def key(arm, mode):
    if (arm, mode) not in s.KEYS:
        raise ValueError("Unplanned condition")
    return arm + "_" + mode


def root(arm, mode, first):
    if first < 0 or first % BEAT:
        raise ValueError("Invalid record")
    return s.W / "output" / key(arm, mode) / f"{first:06d}"


def condition(net, arm, fit):
    if arm == "ink":
        return nullcontext()
    delta = e.state(arm, fit)
    if g.identity(delta) != fit["updates"][arm]["terminal"]:
        raise ValueError("Changed update")
    return g.install(net.model, delta, origin=fit["gpu"]["origin"])


def issue(net, cache, arm, mode, sig):
    planned, rejected = schedule(cache.turns, mode)
    tag = c.digest(sig + key(arm, mode))
    artifacts = []
    resumed = []
    calls = 0
    base = perf_counter()
    for at in range(0, len(planned), BEAT):
        block = planned[at : at + BEAT]
        destination = root(arm, mode, at)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            meta = c.read(destination / "part.json")
            for f, h in meta["files"].items():
                if f not in (RAW, GALLERY):
                    raise ValueError("Unknown shard")
                c.check(destination / f, h)
            resumed.append(at)
        else:
            with TemporaryDirectory(dir=destination.parent) as temp:
                folder = Path(temp) / "part"
                folder.mkdir()
                meta = save(folder, net, cache, block, at, tag)
                c.save(folder / "part.json", meta)
                folder.rename(destination)
        validate(meta, block, at, tag)
        calls += meta["calls"]
        artifacts.append(
            dict(
                first=at,
                sha=c.sha(destination / "part.json"),
                requests=meta["calls"],
                wall_s=meta["wall_s"],
            )
        )
        print(
            key(arm, mode),
            calls,
            "of",
            sum(map(len, planned)),
            round(perf_counter() - base, 2),
            flush=True,
        )
    assert calls + len(rejected) == cache.meta["evaluation"]["calls"][mode]
    return dict(
        calls=calls,
        failures=len(rejected),
        blocks=artifacts,
        resumed=resumed,
        batches=len(planned),
        input_errors=c.digest(c.orjson.dumps(rejected)),
        schedule=storage.order(planned),
        wall_s=perf_counter() - base,
    )


def main(trained):
    t = s.begin("write", gpu=True)
    fit = s.read("fit", trained)
    if not fit["first_verified"]:
        raise RuntimeError("Verification required")
    data = fit["data"]
    bindings = fit["bindings"] | s.bind(
        s.path("fit"), s.R / "write.py", s.M / "ink_writer.py", c.R / "responses.py"
    )
    sig = signature(bindings)
    gpu = {}
    reports = {}
    surface.partner()
    with e.Pages(data, train=False) as cache, e.loaded(gpu) as net:
        if gpu["origin"] != fit["gpu"]["origin"]:
            raise ArithmeticError("Different origin")
        for arm, mode in s.KEYS:
            with condition(net, arm, fit):
                reports[key(arm, mode)] = issue(net, cache, arm, mode, sig)
            assert g.identity(g.snapshot(net.model)) == gpu["origin"]
    s.publish(
        "write",
        t,
        bindings,
        fit=trained,
        data=data,
        conditions=reports,
        signature=sig,
        gpu=gpu,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
