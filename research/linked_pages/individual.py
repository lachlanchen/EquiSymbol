"""Run the same browser and single-request API as a user. No access to a receipt key."""

import gc
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from equisymbol import reading as api
from equisymbol.visual_dialogue import flow, runtime, sibling, surface
from research.mixed_reading import interface as visit
from research.visual_replay.browser import all_files

from . import closure, project as p, sources, fit
from .free import device, ARMS, E, C, W, c, r

OUT = W / "individual"
SEAL = E / "individual.json"
DEMO = ("en-notes", "en-reversed", "zh-notes", "zh-reversed")
HERE = Path("equisymbol")
CODE = (
    C / "individual.py",
    "research/mixed_reading/interface.py",
    "research/consultation/visit.py",
    "research/visual_replay/browser.py",
    "research/visual_input/room.py",
    *[
        HERE / (k + ".py")
        for k in ("reading", "stream_room", "book_chat", "reading_room")
    ],
    *[
        c.M / (k + ".py")
        for k in (
            "flow",
            "layout",
            "mixed",
            "network",
            "perception",
            "printed_question",
            "prompt",
            "runtime",
            "reading",
            "exchange",
            "session",
            "sibling",
            "surface",
        )
    ],
    *visit.plain.CODE,
    *[
        f
        for ui in ("interleaved_ui", "book_chat_ui")
        for f in sorted((HERE / ui).iterdir())
        if f.suffix in (".html", ".css", ".js")
    ],
    *[visit.plain.SAMPLE / f"train-page-{i}.png" for i in range(2)],
)


def qualify(meta, grade, pin):
    if grade["freeze"] != pin or grade["weights"] != meta["weights"]:
        raise ValueError("Mismatch between comparison and archived weights")
    action = grade["decision"]
    candidate = action["scope_limited"]
    for arm in ARMS[1:]:
        wins = all(
            grade["results"][split + "/pair"]["primary"][arm + "-predict"]["lower"] > 0
            for split in sources.HOLD
        )
        if wins != action["primary"][arm]:
            raise ValueError("Incorrect qualification")
    extra = all(
        grade["results"][split + "/pair"]["primary"]["fork-regular"]["lower"] > 0
        for split in sources.HOLD
    )
    ordinary, predictive = (action["primary"][k] for k in ARMS[1:])
    expected = (
        "fork"
        if predictive and (extra or not ordinary)
        else ("regular" if ordinary else None)
    )
    if expected != candidate or extra != action["additional_prediction"]:
        raise ValueError("Changed selection")
    return candidate


def chosen(rows):
    return [x for x in rows if x["task"] in sources.HOLD and x["section"] == "pair"]


def plan(panel, deck, prompts):
    selected = chosen(panel)
    if len(selected) != 800 or len({a["id"] for a in selected}) != len(selected):
        raise ValueError("Incomplete paired receipt cohort")
    for row in selected:
        msg = row["message"]
        keys = msg["chunks"]
        if len(keys) != 4 or len(msg["planes"]) != 2:
            raise ValueError(
                "Expected two original photographs and two pieces of writing"
            )
        pieces = tuple(
            p.open_cells(prompts if i % 2 else deck, key) for i, key in enumerate(keys)
        )
        yield row, pieces


def check(row, turn, view):
    msg = row["message"]
    if not (
        turn.question.glyphs.fingerprint == msg["ink"]
        and view["route"] == "inline"
        and view["positions"] == row["n"] == turn.result.prompt_positions
        and view["pictures"] == [plane["n"] for plane in msg["planes"]]
        and turn.result.reused == 0
    ):
        raise ValueError("The single request differs from the paired study")


def collect(reader, root, panel, cards):
    records, seen, times = [], set(), []
    start = device.tick()
    with (
        ZipFile(cards) as deck,
        ZipFile(p.ROOT / p.FILES[-1]) as prompts,
        ZipFile(root / "answers.zip", "x") as packets,
    ):
        for row, pieces in plan(panel, deck, prompts):
            t = device.tick()
            turn, view = reader.read_stream(*pieces, limit=p.LIMIT)
            answer = turn.result.answer
            # Both editable carriers, including the pre-join mark sequence.
            emission = r.archive(packets, seen, answer)
            elapsed = device.tick() - t
            check(row, turn, view)
            times.append(elapsed)
            records.append(
                dict(
                    id=row["id"],
                    task=row["task"],
                    language=row["language"],
                    limit=p.LIMIT,
                    view=view,
                    seconds=elapsed,
                    **emission,
                )
            )
            if len(times) % 100 == 0:
                print(reader.model.name, len(times), round(sum(times), 3), flush=True)
    duration = device.tick() - start
    c.rows(root / "answers.jsonl.gz", records)
    return dict(
        calls=len(times),
        positions=sum(x["view"]["positions"] for x in records),
        steps=sum(len(x["record"]["feedback"]) for x in records),
        packets=len(seen),
        total_s=sum(times),
        median_s=float(np.median(times)),
        p95_s=float(np.percentile(times, 95)),
        first_s=times[0],
        including_inputs_s=duration,
    )


def prepared(meta, arm, d):
    expected = meta["weights"][arm]
    if arm == "predict":
        model = runtime.load(arm, device=d, expected=expected)
    else:
        rec = c.read(E / (arm + ".json"), meta[arm])
        if rec["weights"] != expected:
            raise ValueError("Wrong continuation")
        model = sibling.load(
            "linked-" + arm,
            fit.files(arm)[2],
            expected=expected,
            base=rec["gpu"]["base"]["sha256"],
            device=d,
        )
    if model.about["components"]["adapter"] != 6225920:
        raise ValueError("Unexpected trainable count")
    surface.partner()
    return api.Reader(flow.Reader(model))


def sample(job, root, meta, arm, panel, cards):
    root.mkdir()
    torch.cuda.reset_peak_memory_stats()
    before = device.energy(job.gpus)
    t = device.tick()
    reader = prepared(meta, arm, job.device)
    t1 = device.tick()
    ready = device.energy(job.gpus)
    times = collect(reader, root, panel, cards) if panel else None
    done = device.energy(job.gpus)
    t2 = device.tick()
    photos = visit.exercise(reader, root / "browser", "notes", reader)
    t3 = device.tick()
    after = device.energy(job.gpus)
    peak = torch.cuda.max_memory_allocated()
    if peak > 19 << 30 or tuple(photos) != DEMO:
        raise RuntimeError("Browser or memory contract failed")
    return dict(
        model=reader.model.about,
        restore_s=t1 - t,
        peak=peak,
        receipt_pass_s=t2 - t1,
        times=times,
        browser_s=t3 - t2,
        notes=photos,
        energy=dict(
            before=before,
            ready=ready,
            done=done,
            after=after,
            joules=device.difference(before, after),
            receipt_joules=device.difference(ready, done),
        ),
    )


def inputs(pin, decision, margins, protocol):
    refs = c.pins(CODE)
    refs.update(
        {
            str(E / "freeze.json"): pin,
            str(E / "result.json"): decision,
            str(E / "margins.json"): margins,
            str(E / "individual.md"): protocol,
        }
    )
    c.verify(refs)
    meta = closure.closed(pin)
    grade = c.read(E / "result.json", decision)
    c.verify(grade["bindings"])
    early = c.read(E / "margins.json", margins)
    c.verify(early["bindings"])
    assert early["bindings"][str(E / "result.json")] == decision
    selected = qualify(meta, grade, pin)
    plan = p.meta(meta["inputs"])
    assert plan["sources"] == grade["sources"]
    for i in (2, 3):
        c.check(p.ROOT / p.FILES[i], plan["files"][p.FILES[i]])
    panel = list(c.consume(p.ROOT / p.FILES[2], plan["files"][p.FILES[2]]))
    _, cards = sources.inputs(plan["sources"], "held")
    return refs, meta, selected, panel, cards


def collect_all(pin, decision, margins, protocol):
    tick = c.start()
    if SEAL.exists() or OUT.exists():
        raise FileExistsError(SEAL)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    refs, meta, selected, panel, cards = inputs(pin, decision, margins, protocol)
    times = {}
    with TemporaryDirectory(dir=W) as working:
        root = Path(working) / "runs"
        root.mkdir()
        with device.job(0.78) as job:
            assert tuple(job.gpus) == (0,)
            for arm in ARMS:
                run = selected and arm in ("predict", selected)
                times[arm] = sample(
                    job, root / arm, meta, arm, panel if run else None, cards
                )
                print("done", arm, times[arm]["times"], flush=True)
                gc.collect()
                torch.cuda.empty_cache()
        c.verify(refs)
        files = all_files(root)
        root.rename(OUT)
    print(
        "sealed",
        c.save(
            SEAL,
            dict(
                bindings=refs,
                weights=meta["weights"],
                source=pin,
                files=files,
                selection=selected,
                arms=times,
                cost=c.cost(tick),
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    collect_all(*sys.argv[1:])
