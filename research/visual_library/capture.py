"""Separate the uncontrolled lookup from all three supplied-page conditions."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys

from safetensors.torch import load_file

from equisymbol.visual_dialogue import (
    network as n,
    library,
    prompt,
    columns,
    surface,
    volume,
)
from research.visual_dialogue import common as c, device, responses
from . import ledger as log, fit, choose as d, prepare

SEAL = d.E / "freeze.json"


def inputs(pin):
    spec = fit.check(pin)
    files = {**spec["bindings"], str(fit.FIT): pin, **c.pins(log.CODE)}
    c.verify(files)
    return files, spec, d.source(spec["requests"], "review")


def activate(trunk, spec, arm):
    if arm == "untouched":
        return None
    delta = n.Update(trunk)
    delta.load_state_dict(load_file(c.check(fit.WEIGHTS, spec["weights"])), strict=True)
    return delta.eval().requires_grad_(False).to(trunk.device)


def page_jobs(trunk, proc, delta, question, tables, hide):
    live = [i for i, t in enumerate(tables) if t is not None]
    result = [None] * len(tables)
    if live:
        planes = {}
        batch = []
        for i in live:
            table = tables[i]
            key = id(table)
            if key not in planes:
                planes[key] = library.photograph(proc, table, labels=not hide)
            batch.append((question[i], planes[key], table))
        for i, answer in zip(
            live, library.select(trunk, proc, batch, delta), strict=True
        ):
            result[i] = answer
    return result


def write(book, proc, trunk, delta, r, z, seen, counts):
    before = device.tick()
    asks = [
        prompt.Plane.prepare(proc, log.picture(q), prompt.ASK) for q in r["questions"]
    ]
    assert len(asks) == 4
    ready = device.tick()
    headings = library.titles(trunk, proc, asks, delta)
    title_written = device.tick()
    actual = [library.read_page(book, title) for title in headings]
    own = [page for page, status in actual]
    accessed = device.tick()
    drawn = page_jobs(trunk, proc, delta, asks, own, False)
    actual_written = device.tick()
    # Only now access the supplied page. All controls call the decoder independently.
    supplied = log.presented(book, r)
    other = {
        key: page_jobs(trunk, proc, delta, asks, [table] * len(asks), key == "blind")
        for key, table in supplied.items()
    }
    supplied_written = device.tick()
    turns = []
    for j, (q, title, (table, status)) in enumerate(
        zip(r["questions"], headings, actual, strict=True)
    ):
        head = dict(limit=columns.MAX_TITLE, **responses.archive(z, seen, title))
        views = {}
        for condition in log.VIEWS:
            t = table if condition == "actual" else supplied[condition]
            result = drawn[j] if condition == "actual" else other[condition][j]
            if result is None:
                assert t is None and condition == "actual"
                views[condition] = None
                continue
            views[condition] = dict(
                input=log.summary(t, condition == "blind"),
                answer=log.archive(z, seen, result),
            )
            counts[condition] += 1
        turns.append(
            dict(question=q["question"], title=head, status=status, views=views)
        )
        counts["requests"] += 1
    end = device.tick()
    record = dict(source=log.identity(r), turns=turns)
    time = dict(
        rank=r["rank"],
        load_s=ready - before,
        head_s=title_written - ready,
        lookup_s=accessed - title_written,
        actual_s=actual_written - accessed,
        supplied_s=supplied_written - actual_written,
        archive_s=end - supplied_written,
        end_to_end_s=actual_written - before,
    )
    return record, time


def capture(arm, pin):
    clock = c.start()
    result, folder = log.locations(arm)
    if result.exists() or folder.exists():
        raise FileExistsError(folder)
    files, spec, source = inputs(pin)
    log.HOME.mkdir(exist_ok=True, parents=True)
    gpu = {}
    counts = Counter()
    seen = set()
    with TemporaryDirectory(dir=log.HOME) as tmp:
        dest = Path(tmp) / arm
        dest.mkdir()
        responses = []
        timing = []
        with volume.library() as book, ZipFile(dest / log.FILES[1], "x") as bundle:
            surface.partner()
            proc = prepare.views.processor()
            with device.open_reader(gpu) as trunk:
                delta = activate(trunk, spec, arm)
                mark = device.tick()
                for j, r in enumerate(source, 1):
                    claims, times = write(
                        book, proc, trunk, delta, r, bundle, seen, counts
                    )
                    responses.append(claims)
                    timing.append(times)
                    if j == 1 or j % 8 == 0:
                        print(
                            "replies",
                            arm,
                            j,
                            len(seen),
                            round(device.tick() - mark, 2),
                            flush=True,
                        )
        assert gpu["base"] == spec["gpu"]["base"] and counts["requests"] == 896
        c.rows(dest / log.FILES[0], responses)
        c.rows(dest / log.FILES[2], timing)
        archived = {s: c.sha(dest / s) for s in log.FILES}
        c.verify(files)
        dest.rename(folder)
    record = dict(
        fit=pin,
        arm=arm,
        bindings=files,
        files=archived,
        packets=len(seen),
        seconds={k: sum(t[k] for t in timing) for k in timing[0] if k.endswith("_s")},
        counts=counts,
        gpu=gpu,
        cost=c.cost(clock),
    )
    print("release", arm, c.save(result, record), record["cost"])


def open_both(pin, releases):
    files, spec, source = inputs(pin)
    if set(releases) != set(log.ARMS):
        raise ValueError("Require both complete releases")
    logs = {}
    for arm in log.ARMS:
        result, _ = log.locations(arm)
        rec = c.read(result, releases[arm])
        if rec["fit"] != pin or rec["gpu"]["base"] != spec["gpu"]["base"]:
            raise ValueError("Different or missing parent model")
        logs[arm] = log.verify(arm, releases[arm], files, source)
    return files, spec, source, logs


def freeze(pin, base, trained):
    clock = c.start()
    if SEAL.exists():
        raise FileExistsError(SEAL)
    releases = dict(untouched=base, adapted=trained)
    files, spec, source, logs = open_both(pin, releases)
    record = dict(
        bindings=files,
        releases=releases,
        fit=pin,
        requests=spec["requests"],
        groups=len(source),
        counts={k: sum(len(item["turns"]) for item in log) for k, log in logs.items()},
        cost=c.cost(clock),
    )
    print("sealed", c.save(SEAL, record), record["counts"], record["cost"])


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        freeze(*sys.argv[2:])
    else:
        capture(*sys.argv[1:])
