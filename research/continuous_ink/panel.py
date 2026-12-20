"""Measure the reader from PNG bytes through the full answer using the existing clock."""

from collections import Counter
import gc
from math import ceil
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from research.visual_dialogue import prepare, responses, single
from research.visual_replay import panel as old
from .check import E, W, R, c, prior, device, layout, surface
from . import check


def compare_cost(setup, base, full):
    saving = base["median_s"] - full["median_s"]
    extra = setup["continuous"]["build_s"] - setup["segmented"]["build_s"]
    return dict(
        ratio=base["median_s"] / full["median_s"],
        saved_s=saving,
        extra_start_s=extra,
        panels_to_recover=max(1, ceil(extra / saving)) if saving > 0 else None,
    )


def exact(arm):
    return (
        arm["items"] == 52
        and arm["comparisons"] == arm["identical"] > 0
        and arm["max_abs"] == 0
        and arm["equal_prompts"] == arm["equal_packets"] == 52
        and arm["equal_runs"] == arm["runs"] == 416
        and all(arm["history"].get(name) == 52 for name in ("segmented", "continuous"))
    )


def passed(arms):
    return set(arms) == set(prior.ARMS) and all(
        exact(a) and a["timing"]["saved_s"] > 0 for a in arms.values()
    )


def arm(root, trunk, key, info, proc, detector, rows, frames, planes):
    originals = [old.source(row, frames) for row in rows]
    readers = check.make(trunk, key, info, proc, detector)
    labels = ("segmented", "continuous")
    setup = readers[2]
    traces, answers = old.observations(*readers[:2], rows, originals, planes)
    comparisons = []
    seen = set()
    history = Counter()
    stats = {k: [] for k in labels}
    archive = root / (key + ".zip")
    ledger = root / (key + ".jsonl.gz")
    with ZipFile(archive, "x") as z:
        for trace, prior_row, both in zip(traces, rows, answers, strict=True):
            sample = {}
            for name, answer in zip(labels, both, strict=True):
                sample[name] = old.archive(z, seen, answer, prior_row)
                history[name] += int(single.change(prior_row, sample[name])["all"])
            same = single.change(sample[labels[0]], sample[labels[1]])
            comparisons.append(
                dict(initial=sample, equal=same, observation=trace, timed=[])
            )
        for rep in range(4):
            for i in (0, 1) if rep % 2 == 0 else (1, 0):
                name = labels[i]
                built, times, metrics = old.timed([0], readers[i], rows, originals)
                stats[name].append(metrics)
                for record, source, answer, t in zip(
                    comparisons, rows, built, times, strict=True
                ):
                    saved = old.archive(z, seen, answer, source)
                    same = single.change(record["initial"][labels[0]], saved)
                    record["timed"].append(
                        dict(name=name, repeat=rep, answer=saved, equal=same, time=t)
                    )
                print(
                    key,
                    name,
                    rep,
                    round(metrics["panel_s"], 3),
                    metrics["decisions"],
                    flush=True,
                )
    pin = c.rows(ledger, comparisons)
    with ZipFile(archive) as z:
        stored = set()
        for x in c.consume(ledger, pin):
            for rec in (*x["initial"].values(), *(y["answer"] for y in x["timed"])):
                responses.replay(z, rec, stored)
        assert seen == stored and len(seen) == len(z.infolist())
    aggregate = {k: old.summary(v) for k, v in stats.items()}
    timed = [t for item in comparisons for t in item["timed"]]
    return dict(
        items=len(comparisons),
        history=history,
        setup=setup,
        details=stats,
        summary=aggregate,
        timing=compare_cost(setup, aggregate["segmented"], aggregate["continuous"]),
        comparisons=sum(t["comparisons"] for t in traces),
        identical=sum(t["n_same"] for t in traces),
        max_abs=max(t["max_abs"] for t in traces),
        equal_prompts=sum(t["positions_equal"] for t in traces),
        equal_packets=sum(x["equal"]["all"] for x in comparisons),
        runs=len(timed),
        equal_runs=sum(t["equal"]["all"] for t in timed),
    )


def run(pin):
    tick = c.start()
    path = E / "result.json"
    dest = W / "comparison"
    if path.exists() or dest.exists():
        raise FileExistsError(dest)
    trial = c.read(E / "trial.json", pin)
    doc, refs, info = check.prerequisites(trial["attention"])
    if not (
        trial["passed"]
        and check.accepted(trial["groups"])
        and refs == trial["bindings"]
    ):
        raise ValueError("Incomplete developer check")
    refs.update(
        {
            str(E / "trial.json"): pin,
            **c.pins([R / "panel.py", prior.R / "panel.py", c.R / "responses.py"]),
        }
    )
    frozen = c.closed("freeze.json", doc["freeze"])
    indices = list(single.chosen(c.roster(frozen["panel"])))
    assert indices == doc["rows"]
    W.mkdir(parents=True, exist_ok=True)
    arms = {}
    gpu = {}
    with (
        TemporaryDirectory(dir=W) as tmp,
        ZipFile(c.frames(frozen["panel"])) as frames,
        prepare.Planes("panel", frozen["planes"]) as planes,
    ):
        root = Path(tmp) / "runs"
        root.mkdir()
        with device.open_reader(gpu) as trunk:
            proc = device.pp.processor()
            sensor = layout.detector(trunk.device)
            surface.partner()
            for key in prior.ARMS:
                rows = old.verify_rows(doc, key, indices)
                arms[key] = arm(
                    root, trunk, key, info, proc, sensor, rows, frames, planes
                )
                gc.collect()
                torch.cuda.synchronize()
        gpu["peak_all"] = max(
            [gpu["allocated_peak"]]
            + [
                max(sample["prior_peak"], sample["peak_bytes"])
                for a in arms.values()
                for side in a["details"].values()
                for sample in side
            ]
        )
        if gpu["peak_all"] > 19 << 30:
            raise MemoryError("Exceeded GPU ceiling")
        c.verify(refs)
        files = {p.name: c.sha(p) for p in root.iterdir()}
        root.rename(dest)
    eligible = passed(arms)
    result = dict(
        bindings=refs,
        trial=pin,
        files=files,
        arms=arms,
        passed=eligible,
        gpu=gpu,
        cost=c.cost(tick),
    )
    print(
        "application",
        eligible,
        c.save(path, result),
        {k: a["timing"] for k, a in arms.items()},
        flush=True,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
