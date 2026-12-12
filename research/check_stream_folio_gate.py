"""Measure a page switch with the already trained detector, without transcriptions."""

from __future__ import annotations
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import sys
import time

from radial.stream_column_gate import inspect
from radial.stream_print_columns import Columns, Policy
from research.calibrate_stream_columns import (
    checked,
    verify_selection,
    fit_bytes,
    inputs,
    ROSTER,
    LOCAL,
    PUBLIC,
    cpu,
    receipt,
    save_rows,
    image_from,
    load_rows,
)
from research.stream_plate_sources import acquire, PRIVATE as PLATES, PUBLIC as CHART
from research.stream_legend import sha, write

PLAN = "95c390fb64c816bc7894b6e0886db7388c7a37c80b9d5cee219fcb226b0e7cb7"
CONTROLS = "3aab2ab9e11e3d12b01f2a2d90435ef158c4ccde96b5fb85f8422af5b7ab139e"
OPTICAL = "9127ff34b7072a5f84adc29dbdfd7db65b5a3c978fa19e219d514e41bc4eca9d"
ROOT = PUBLIC / "routing"
TEMP = LOCAL / "routing"
NEGATIVE = CHART / "routing/sources.json"
SELECT = ROOT / "selection.json"
FREEZE = ROOT / "freeze.json"
PARTITIONS = ("test", "new", "control", "other")
LEVELS = tuple(i / 100 for i in range(25, 86, 5))


def sources():
    card = checked(NEGATIVE, CONTROLS)
    paths = checked(PLATES / "routing/paths.json", card["index"])
    for k, v in paths.items():
        if card["counts"][k]["n"] != len(v):
            raise ValueError("earlier panel changed")
    return paths


def code():
    if sha(ROOT / "plan.md") != PLAN:
        raise ValueError("unexpected policy")
    return {
        str(p): sha(p)
        for p in (
            Path(__file__),
            ROOT / "plan.md",
            "research/stream_plate_sources.py",
            "radial/stream_column_gate.py",
            "radial/stream_print_columns.py",
            "research/calibrate_stream_columns.py",
            PUBLIC / "selection.json",
            NEGATIVE,
        )
    }


def pages(part):
    for case, raw in inputs(ROSTER, part):
        yield (
            dict(
                domain="ancient",
                group=case["group"],
                kind="target",
                positive=True,
                ordinal=case["ordinal"],
                sha=case["image"],
            ),
            image_from(raw),
        )
    paths = sources()
    for part in ("dev",) if part == "dev" else PARTITIONS:
        for j, case in enumerate(paths[part]):
            yield (
                dict(
                    domain=part,
                    group=case["book"],
                    kind=case["kind"],
                    positive=False,
                    ordinal=j,
                    sha=case["png"],
                ),
                acquire(case).convert("RGB"),
            )


def sensor():
    choice = verify_selection(OPTICAL)
    return Columns.load(
        None,
        LOCAL / "cells.safetensors",
        fit_bytes(choice["fit"]),
        Policy(**choice["policies"][choice["best"]]),
    )


def extract(part):
    started = time.perf_counter()
    model = sensor()
    rows = []
    for record, page in pages(part):
        t = time.perf_counter()
        desc, cells = inspect(model, page)
        rows.append(dict(**record, layout=asdict(desc), seconds=time.perf_counter() - t))
        if len(rows) % 50 == 0:
            print(part, len(rows), round(time.perf_counter() - started, 2), flush=True)
    assert len(rows) == (302 if part == "dev" else 693)
    if len({r["sha"] for r in rows}) != len(rows):
        raise ValueError("duplicate original inputs")
    return rows


def evaluate(rows, level):
    control = Counter()
    active = Counter()
    total = 0
    success = 0
    for record in rows:
        accept = level is not None and record["layout"]["strength"] >= level
        if record["positive"]:
            total += 1
            success += accept
        else:
            name = record["domain"] + "/" + record["group"]
            control[name] += 1
            active[name] += accept
    groups = {k: dict(n=v, trigger=active[k]) for k, v in control.items()}
    return dict(
        level=level,
        positive=total,
        selected=success,
        false=active.total(),
        controls=control.total(),
        groups=groups,
    )


def choose(rows):
    trials = [evaluate(rows, k) for k in LEVELS]
    choice = next((t for t in trials if not t["false"]), evaluate(rows, None))
    return dict(trials=trials, selected=choice, admitted=choice["selected"] >= 18)


def development(pin):
    if not pin or sha(SELECT) != pin:
        raise ValueError("wrong cutoff")
    pick = checked(SELECT, pin)
    if pick["code"] != code() or pick["primary"] != OPTICAL:
        raise ValueError("changed gate")
    data = list(load_rows(TEMP / "development.jsonl.gz", pick["rows"]))
    if choose(data) != pick["choice"]:
        raise ValueError("different decision")
    return pick


def run(part, pin=None):
    start = time.perf_counter()
    cg = cpu()
    if part not in ("dev", "test"):
        raise ValueError("partition")
    outfile = SELECT if part == "dev" else FREEZE
    if outfile.exists():
        raise FileExistsError("retain earlier decision")
    plan = code()
    settings = development(pin) if part == "test" else None
    rows = extract(part)
    if settings is None:
        result = dict(choice=choose(rows), rows=save_rows(TEMP / "development.jsonl.gz", rows))
    else:
        dev = list(load_rows(TEMP / "development.jsonl.gz", settings["rows"]))
        if {r["sha"] for r in dev}.intersection(r["sha"] for r in rows):
            raise ValueError("overlap with calibration")
        level = settings["choice"]["selected"]["level"]
        result = dict(
            selection=pin, test=evaluate(rows, level), rows=save_rows(TEMP / "observed.jsonl.gz", rows)
        )
    assert code() == plan
    write(
        outfile,
        dict(
            code=plan,
            roster=ROSTER,
            primary=OPTICAL,
            prior=CONTROLS,
            resources=receipt(cg, start),
            **result,
        ),
    )
    print(sha(outfile), result["test"] if settings else result["choice"]["selected"], receipt(cg, start))


if __name__ == "__main__":
    run(*sys.argv[1:])
