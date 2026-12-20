"""Generate all free replies before scoring any of them. No reference file is opened."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys

from safetensors.torch import load_file

from equisymbol.visual_dialogue import network as n, surface
from . import common as c, device, fit, prepare, responses as r

OUT = c.E / "replies"
HOME = c.W / "replies"
FILES = ("responses.jsonl.gz", "runtime.jsonl.gz", "pictures.zip")
CODE = (
    c.R / "capture.py",
    c.R / "responses.py",
    fit.CODE,
    c.R / "prepare.py",
    "radial/stream_exchange.py",
)


def identify(arm):
    if arm not in c.ARMS:
        raise ValueError("Unknown generator")
    return OUT / (arm + ".json"), HOME / arm


def matched(planes, answers, predict):
    a = fit.check_arm("answers", answers)
    b = fit.check_arm("predict", predict, a["prefix"])
    assert a["weights"] != b["weights"]
    for k in ("initial", "parameters", "order", "tasks", "counts", "bindings"):
        assert a[k] == b[k]
    assert a["gpu"]["base"] == b["gpu"]["base"]
    # The target views are held equal, even on the reference arm with zero
    # coefficient. They never enter evaluation.
    metadata = c.closed("planes-panel.json", planes)
    train = c.closed("planes-fit.json", a["bindings"][str(c.E / "planes-fit.json")])
    tr = c.closed("training.json", train["receipt"])
    assert tr["bindings"][str(c.E / "panel.json")] == metadata["receipt"]
    bindings = {
        **a["bindings"],
        **metadata["bindings"],
        **c.pins(CODE),
        str(c.E / "planes-panel.json"): planes,
        str(c.E / "answers.json"): answers,
        str(c.E / "predict.json"): predict,
    }
    c.verify(bindings)
    return bindings, c.roster(metadata["receipt"]), {"answers": a, "predict": b}


def activate(trunk, arm, info):
    if arm == "untouched":
        return None
    delta = n.Update(trunk)
    delta.load_state_dict(
        load_file(c.check(fit.files(arm)[2], info[arm]["weights"])), strict=True
    )
    return delta.requires_grad_(False).eval().to(trunk.device)


def generate(trunk, delta, cache, roster, folder):
    groups = r.plan(cache.turns)
    init = device.tick()
    surface.partner()
    ready = device.tick()
    calls = []
    schedule = []
    seen = set()
    with ZipFile(folder / FILES[2], "w") as bundle:
        for j, group in enumerate(groups):
            before = device.tick()
            transfers = []
            inputs = []
            for q in group:
                row = cache.turns[q.i]
                transfers.append(r.bind_row(roster[q.i], row, q, j))
                inputs.append(cache.prompt(row["variants"][q.key]))
            loaded = device.tick()
            results = n.generate(trunk, inputs, delta, limit=group[0].limit)
            finished = device.tick()
            for bind, response in zip(transfers, results, strict=True):
                calls.append({**bind, **r.archive(bundle, seen, response)})
            after = device.tick()
            schedule.append(
                dict(
                    batch=j,
                    n=len(group),
                    max_prompt=max(x.n for x in group),
                    prompt=sum(x.n for x in group),
                    decisions=sum(len(s.feedback) for s in results),
                    padded_decisions=len(group) * max(len(s.feedback) for s in results),
                    shapes=sum(len(s.raw) for s in results),
                    glyphs=sum(len(s.displayed.ink) for s in results),
                    load_s=loaded - before,
                    network_and_stream_s=finished - loaded,
                    archive_s=after - finished,
                )
            )
            if j % 16 == 0 or j + 1 == len(groups):
                print(
                    "emit",
                    j + 1,
                    len(groups),
                    len(calls),
                    len(seen),
                    round(after - ready, 2),
                    flush=True,
                )
    stored = device.tick()
    assert len(calls) == 3271 and len(roster) == 1165
    c.rows(folder / FILES[0], calls)
    c.rows(folder / FILES[1], schedule)
    return dict(
        files={k: c.sha(folder / k) for k in FILES},
        batches=len(groups),
        order=r.order(groups),
        requests=len(calls),
        unique_packets=len(seen),
        catalog_s=ready - init,
        production_s=stored - ready,
        throughput=summarize(schedule),
    )


def summarize(schedule):
    counts = {
        k: sum(a[k] for a in schedule)
        for k in (
            "n",
            "prompt",
            "decisions",
            "padded_decisions",
            "shapes",
            "glyphs",
            "load_s",
            "network_and_stream_s",
            "archive_s",
        )
    }
    counts["decisions_s"] = counts["decisions"] / counts["network_and_stream_s"]
    counts["glyphs_s"] = counts["glyphs"] / counts["network_and_stream_s"]
    return counts


def run(arm, planes, answers, predict):
    clock = c.start()
    dest, folder = identify(arm)
    if dest.exists() or folder.exists():
        raise FileExistsError(folder)
    bindings, roster, info = matched(planes, answers, predict)
    HOME.mkdir(parents=True, exist_ok=True)
    with prepare.Planes("panel", planes) as cache, TemporaryDirectory(dir=HOME) as tmp:
        pending = Path(tmp) / arm
        pending.mkdir()
        gpu = {}
        with device.open_reader(gpu) as trunk:
            delta = activate(trunk, arm, info)
            report = generate(trunk, delta, cache, roster, pending)
        assert gpu["base"] == info["predict"]["gpu"]["base"]
        c.verify(bindings)
        pending.rename(folder)
    report.update(
        bindings=bindings,
        gpu=gpu,
        arm=arm,
        planes=planes,
        delta=info.get(arm, {}).get("weights"),
        cost=c.cost(clock),
    )
    print("ready", arm, c.save(dest, report), flush=True)


def open_files(arm, pin):
    dest, folder = identify(arm)
    meta = c.closed(dest.relative_to(c.E), pin)
    if meta["arm"] != arm or set(meta["files"]) != set(FILES):
        raise ValueError("Missing outputs")
    for name, h in meta["files"].items():
        c.check(folder / name, h)
    return meta, folder


def outputs(arm, pin):
    meta, folder = open_files(arm, pin)
    return list(c.consume(folder / FILES[0], meta["files"][FILES[0]]))


def replay(arm, pin, bindings, cache, roster, info):
    meta, folder = open_files(arm, pin)
    assert meta["bindings"] == bindings and meta["delta"] == info.get(arm, {}).get(
        "weights"
    )
    groups = r.plan(cache.turns)
    assert meta["order"] == r.order(groups) and meta["batches"] == len(groups)
    calls = c.consume(folder / FILES[0], meta["files"][FILES[0]])
    schedule = list(c.consume(folder / FILES[1], meta["files"][FILES[1]]))
    assert summarize(schedule) == meta["throughput"]
    seen = set()
    stops = Counter()
    marks = Counter()
    distinct = 0
    with ZipFile(folder / FILES[2]) as z:
        for j, (batch, timing) in enumerate(zip(groups, schedule, strict=True)):
            decisions = []
            shapes = glyphs = 0
            for q in batch:
                expected = r.bind_row(roster[q.i], cache.turns[q.i], q, j)
                row = next(calls)
                assert expected == {k: row[k] for k in expected}
                answer = r.replay(z, row, seen)
                stops[answer.stop] += 1
                marks.update(
                    valid=int(answer.complete),
                    no_text=int(answer.text is None),
                    different=int(row["marks"] != row["packet"]),
                    tied=sum(s.ties > 1 for s in answer.decisions),
                )
                decisions.append(len(answer.feedback))
                shapes += len(answer.raw)
                glyphs += len(answer.displayed.ink)
                distinct += 1
            assert (
                timing["batch"] == j
                and timing["n"] == len(batch)
                and timing["prompt"] == sum(x.n for x in batch)
                and timing["max_prompt"] == max(x.n for x in batch)
                and timing["decisions"] == sum(decisions)
                and timing["padded_decisions"] == len(batch) * max(decisions)
                and (shapes, glyphs) == (timing["shapes"], timing["glyphs"])
            )
        assert next(calls, None) is None
        assert distinct == meta["requests"] == 3271
        assert len(seen) == len(z.infolist()) == meta["unique_packets"]
    return dict(
        count=distinct,
        stops=stops,
        streams=marks,
        packets=len(seen),
        order=meta["order"],
    )


def seal(planes, answers, predict, *pins):
    clock = c.start()
    if len(pins) != len(c.ARMS):
        raise ValueError("Need all three closed arm receipts")
    bindings, roster, info = matched(planes, answers, predict)
    arms = dict(zip(c.ARMS, pins, strict=True))
    for arm, pin in arms.items():
        open_files(arm, pin)
    results = {}
    with prepare.Planes("panel", planes) as cache:
        for arm, pin in arms.items():
            results[arm] = replay(arm, pin, bindings, cache, roster, info)
            print("recovered", arm, results[arm], flush=True)
    assert len(set(v["order"] for v in results.values())) == 1
    for arm, pin in arms.items():
        open_files(arm, pin)
        bindings[str(identify(arm)[0])] = pin
    print(
        "joint",
        c.save(
            c.E / "freeze.json",
            dict(
                bindings=bindings,
                planes=planes,
                arms=arms,
                panel=cache.meta["receipt"],
                replay=results,
                cost=c.cost(clock),
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "seal":
        seal(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
