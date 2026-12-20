"""Compare the real two-upload inference path to the sealed grouped evaluation."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from equisymbol.visual_dialogue import layout, session, surface
from . import capture, common as c, device, prepare, responses as r

SPEC = c.E / "single.md"
PIN = "9289c4b9598ed66451d817d53ee7ceb79859270773139e337a696743bed85c5f"
STUDY = c.E / "single.json"
PRIVATE = c.W / "single"
CODE = (
    c.R / "single.py",
    c.M / "runtime.py",
    c.M / "session.py",
    c.M / "layout.py",
    "equisymbol/visual_trace.py",
    layout.WEIGHT,
)
FIELDS = (
    "packet",
    "raw",
    "stop",
    "text",
    "feedback",
    "boundaries",
    "multiplicity",
    "all",
)


def chosen(roster):
    counts = Counter()
    for i, x in enumerate(roster):
        k = x["task"], x["subset"], x["language"]
        counts[k] += 1
        if counts[k] <= 2:
            yield i


def change(left, right):
    old = left["record"]
    new = right["record"]
    status = dict(packet=left["packet"] == right["packet"])
    for key in ("raw", "stop", "text", "feedback"):
        status[key] = old[key] == new[key]
    a, b = old["boundaries"], new["boundaries"]
    status["boundaries"] = [x[:2] for x in a] == [x[:2] for x in b]
    status["multiplicity"] = [x[2] for x in a] == [x[2] for x in b]
    status["all"] = (
        left["marks"] == right["marks"] and all(status.values()) and old == new
    )
    return status


def compare(a, b):
    if (
        a.ids != b.ids
        or len(a.planes) != len(b.planes)
        or any(
            x.grid != y.grid
            or x.values.dtype != y.values.dtype
            or not torch.equal(x.values, y.values)
            for x, y in zip(a.planes, b.planes, strict=True)
        )
    ):
        raise ValueError("Preprocessing changed the visual request")


def measure(rows):
    return dict(
        n=len(rows),
        equal={k: sum(x["equal"][k] for x in rows) for k in FIELDS},
        inputs=sum(x["n"] for x in rows),
        decisions=sum(len(x["record"]["feedback"]) for x in rows),
        stops=dict(Counter(x["record"]["stop"] for x in rows)),
        seconds={k: sum(x[k] for x in rows) for k in ("prepare_s", "write_s")},
    )


def check_rows(rows, calls, pack, indexes):
    assert [x["row"] for x in rows] == indexes
    seen = set()
    for x in rows:
        old = calls[x["row"]]
        for k in ("id", "n", "page", "question", "limit", "task", "group", "input"):
            assert x[k] == old[k]
        assert change(old, x) == x["equal"]
        r.replay(pack, x, seen)
    assert len(seen) == len(pack.infolist())


def run_one(indexes, path, binds, arm, model, sources, cache):
    meta, folder = capture.open_files(arm, binds["arms"][arm])
    rows = list(c.consume(folder / capture.FILES[0], meta["files"][capture.FILES[0]]))
    calls = {x["row"]: x for x in rows if x["view"] == "photograph"}
    assert len(calls) == 1165
    started = device.tick()
    saved = []
    seen = set()
    with ZipFile(path / (arm + ".zip"), "w") as output:
        for i in indexes:
            old = calls[i]
            page = sources.read(old["page"] + ".png")
            question = sources.read(old["question"] + ".png")
            target = cache.prompt(cache.turns[i]["variants"]["photograph"])
            assert old["n"] == len(target.ids)
            begin = device.tick()
            with model.stream(page, reuse=False) as opened:
                view, physical, past = opened.request(question)
                ready = device.tick()
                if (
                    past is not None
                    or opened.source.hash != old["page"]
                    or view.hash != old["question"]
                    or opened.source.positions is None
                    or view.positions is None
                ):
                    raise ValueError("Wrong pictures in the two-input reader")
                compare(physical, target)
                wall = device.tick()
                result = opened.write(view, limit=old["limit"])
                end = device.tick()
            assert not result.reused and result.prompt_positions == old["n"]
            new = c.orjson.loads(c.orjson.dumps(r.archive(output, seen, result.answer)))
            saved.append(
                dict(
                    **{
                        k: old[k]
                        for k in (
                            "id",
                            "task",
                            "row",
                            "n",
                            "limit",
                            "page",
                            "question",
                            "input",
                            "group",
                        )
                    },
                    **new,
                    equal=change(old, new),
                    prepare_s=ready - begin,
                    write_s=end - wall,
                )
            )
    ledger = path / (arm + ".jsonl.gz")
    pin = c.rows(ledger, saved)
    records = list(c.consume(ledger, pin))
    assert records == saved
    with ZipFile(path / (arm + ".zip")) as z:
        check_rows(records, calls, z, indexes)
    report = dict(
        total=measure(records),
        by_task={
            k: measure([x for x in records if x["task"] == k])
            for k in sorted(set(x["task"] for x in records))
        },
        wall_s=device.tick() - started,
    )
    print("single", arm, report["total"], flush=True)
    return report


def run(seal):
    clock = c.start()
    c.check(SPEC, PIN)
    if PRIVATE.exists() or STUDY.exists():
        raise FileExistsError(STUDY)
    frozen = c.closed("freeze.json", seal)
    refs = {
        **frozen["bindings"],
        str(c.E / "freeze.json"): seal,
        str(SPEC): PIN,
        **c.pins(CODE),
    }
    assert refs[str(layout.WEIGHT)] == layout.CHECKSUM
    roster = c.roster(frozen["panel"])
    indexes = list(chosen(roster))
    assert len(indexes) == 52
    info = {
        k: c.closed(k + ".json", refs[str(c.E / (k + ".json"))]) for k in c.ARMS[1:]
    }
    expense = {}
    reports = {}
    with (
        TemporaryDirectory(dir=c.W) as tmp,
        ZipFile(c.frames(frozen["panel"])) as sources,
        prepare.Planes("panel", frozen["planes"]) as cache,
    ):
        path = Path(tmp) / "replay"
        path.mkdir()
        with device.open_reader(expense) as trunk:
            proc = device.pp.processor()
            detector = layout.detector(trunk.device, layout.WEIGHT)
            surface.partner()
            for arm in c.ARMS:
                update = capture.activate(trunk, arm, info)
                model = session.Model(proc, trunk, detector, delta=update, name=arm)
                reports[arm] = run_one(
                    indexes, path, frozen, arm, model, sources, cache
                )
                del model, update
        assert expense["base"] == info["answers"]["gpu"]["base"]
        files = {x.name: c.sha(x) for x in path.iterdir()}
        c.verify(refs)
        path.rename(PRIVATE)
    out = dict(
        bindings=refs,
        freeze=seal,
        files=files,
        rows=indexes,
        arms=reports,
        gpu=expense,
        cost=c.cost(clock),
    )
    print("ready", c.save(STUDY, out), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
