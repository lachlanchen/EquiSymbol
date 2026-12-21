"""Run each condition from the original picture, including every repeated question."""

from __future__ import annotations

from collections import Counter
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from zipfile import ZipFile

import torch

from research.reading_field import study as d, audit, material
from research.reading_field.study import c

from . import bench as b
from .survey import OUT


def prior(preview, pin):
    verify = d.read("verified-8b", pin)
    emit = d.read("emit-8b", verify["emit"])
    assert preview["data"] == verify["data"] == emit["data"]
    assert preview["fit"] == verify["fit"] == emit["fit"]
    records = audit.records("8b", emit)
    assert len(records) == d.TEST_COUNT
    return records


def account(rows, modes):
    stats = {mode: Counter() for mode in modes}
    for i, row in enumerate(rows):
        assert tuple(row["order"]) == b.order(i, modes)
        assert i == row["index"] and set(modes) == set(row["arms"])
        for mode, arm in row["arms"].items():
            r = stats[mode]
            seen = arm["output"]["record"]
            r["calls"] += 1
            r["decisions"] += len(seen["feedback"])
            r["natural"] += int(seen["valid"])
            r["sites"] += sum(map(prod, arm["grid"])) + (
                prod(arm["grid"][0]) if mode == "variable" else 0
            )
            r["prefix_final"] += arm["prefix"]
            for k in ("allocated_peak", "reserved_peak"):
                r[k] = max(r[k], arm[k])
            for k in ("busy_s", "prepare_s", "forward_s", "write_s", "save_s"):
                r[k] += arm[k]
            source = arm["region"]
            if mode == "variable":
                r["different_pixels"] += int(
                    tuple(source["fixed_box"]) != tuple(source["box"])
                )
                r["unidentified"] += int(source["unidentified"])
            else:
                assert source is None
    return stats


def observation(net, proc, field, page, item, previous, z, known, peaks, modes):
    key = {k: item[k] for k in ("id", "index", "encoded", "rgb")} | dict(
        question=c.digest(item["question"])
    )
    if not key.items() <= previous.items():
        raise ValueError("Different input or order")
    order = b.order(item["index"], modes)
    arms = {}
    for mode in order:
        x = b.call(net, proc, field, page, item["question"], mode, z, known, peaks)
        if mode == "variable":
            b.check_fixed(previous, x["region"])
        arms[mode] = x
    return key | dict(order=order, arms=arms)


def run(pin, original):
    tick = b.start("emit", True)
    plan = b.check("preview", pin)
    bound = b.binding()
    if not bound.items() <= plan["bindings"].items():
        raise ValueError("Changed since preview")
    fit = b.trained(plan["fit"])
    records = prior(plan, original)
    if b.LOCATION.exists():
        raise FileExistsError(b.LOCATION)
    rows = []
    state, peaks = {}, {}
    known = set()
    with TemporaryDirectory(dir=d.STORE) as temp:
        folder = Path(temp) / "messages"
        folder.mkdir()
        with d.restore("8b", state) as (net, proc), ZipFile(
            folder / b.FILES[1], "x", allowZip64=True
        ) as z:
            field = b.table(fit, net.device)
            start = d.NOW()
            for (item, raw), previous in zip(
                material.originals(fit["data"], "transfer"), records, strict=True
            ):
                if len(rows) != item["index"]:
                    raise ValueError("Unexpected source index")
                page = material.picture(raw)
                rows.append(
                    observation(
                        net,
                        proc,
                        field,
                        page,
                        item,
                        previous,
                        z,
                        known,
                        peaks,
                        plan["modes"],
                    )
                )
                if len(rows) % 25 == 0 or len(rows) == 1:
                    print(
                        "read",
                        len(rows),
                        "maximum MiB",
                        max(peaks["allocated_peak"], torch.cuda.max_memory_allocated())
                        >> 20,
                        "wall",
                        round(d.NOW() - start, 3),
                        flush=True,
                    )
        b.final_peaks(state, peaks)
        assert len(rows) == d.TEST_COUNT
        stats = account(rows, plan["modes"])
        c.rows(folder / b.FILES[0], rows)
        files = c.pins(folder / k for k in b.FILES)
        files = {Path(k).name: v for k, v in files.items()}
        folder.rename(b.LOCATION)
    b.publish(
        "emit",
        tick,
        dict(
            preview=pin,
            data=plan["data"],
            fit=plan["fit"],
            original=original,
            modes=plan["modes"],
            state=state,
            stats=stats,
            files=files,
            packets=len(known),
        ),
        bound,
        OUT / "preview.json",
        d.E / "verified-8b.json",
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
