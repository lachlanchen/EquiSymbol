"""Individual public API calls. Join answers only after all output packets are fixed."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
from zipfile import ZipFile
import torch
import cv2
import numpy as np

from equisymbol import reading as api
from equisymbol.visual_dialogue import reading, perception
from . import learn, closure, frames, live_examples
from .collect import c, s, q, HELD, START, W, E, C, device, output

ORDER = ("off", "photo", "choice", "together")
COUNT = 16
OUT = W / "single"
PUB = E / "single"
PRE = E / "single.md"
SEAL = E / "individual.json"
RESULT = E / "individual-score.json"
CODE = (
    "equisymbol/reading.py",
    "equisymbol/reading_ui/read.js",
    "equisymbol/stream_room.py",
    "equisymbol/reading_room.py",
    "equisymbol/visual_dialogue/perception.py",
    "equisymbol/visual_dialogue/flow.py",
    "equisymbol/visual_dialogue/mixed.py",
    C / "live_examples.py",
    C / "single.py",
)


def same(obj):
    return json.loads(json.dumps(obj, ensure_ascii=False, allow_nan=False))


def selected(original, issued, filtered):
    counts = Counter()
    for pos, (x, r) in enumerate(zip(original, issued, strict=True)):
        assert (closure.key(x), x["frame"]) == (closure.key(r), r["frame"])
        if x["split"] != s.TEST:
            continue
        counts[x["group"]] += 1
        if counts[x["group"]] <= COUNT * 2:
            filtered.append((pos, x, r))
    assert set(counts) == set(s.GROUPS)
    assert len(filtered) == COUNT * 2 * len(s.GROUPS)
    assert Counter((x["group"], x["view"]) for _, x, _ in filtered) == Counter(
        {(g, v): COUNT for g in s.GROUPS for v in frames.VIEWS}
    )


def inputs(locked):
    gate = c.read(learn.ASSIGNMENT, locked["choices"])
    c.verify(gate["bindings"])
    sel = learn.restore(gate["fit"])
    original, images = frames.verified(HELD, locked["camera"])
    issued = list(c.consume(learn.CHOICES, gate["choices"]))
    subset = []
    selected(original, issued, subset)
    with ZipFile(images) as f:
        wanted = {i: (a, r) for i, a, r in subset}
        cases = []
        for i, (item, frame, b) in enumerate(frames.photos(gate["panel"], s.TEST)):
            if i in wanted:
                a, r = wanted[i]
                assert closure.key(a) == (item["id"], frame)
                assert frames.recover(f, a)[0] == b
                cases.append((a, r, b))
        assert len(cases) == len(subset)
    return cases, sel


def variants(owner, selector):
    eye = q.Eye()
    return {
        mode: api.Reader(
            owner,
            camera=None
            if mode == "off"
            else perception.Camera(
                mode, selector=selector if mode == "choice" else None, eye=eye
            ),
        )
        for mode in ORDER
    }


def trace_case(reader, arm, case, zipout, seen):
    item, decision, raw = case
    tick = device.tick()
    turn, info = reader.read_stream(raw, limit=item["limit"])
    rec, assets = turn.export(reader.model)
    used = device.tick() - tick
    assert all(rec["files"][k] == c.digest(v) for k, v in assets.items())
    restored = reading.restore({k: assets["question/" + k] for k in reading.PAGE})
    assert (
        restored == turn.question
        and restored.picture().tobytes() == reading.ink.photo(raw).tobytes()
    )
    select = info.get("print", dict(selected="photo", used="photo", fallback=None))
    if arm == "choice":
        assert select["selected"] == decision["selected"]
        assert select["estimates"] == decision["values"]
    if arm != "off":
        obs = turn.optics["question"]
        assert same(obs.inspection.evidence()) == item["eye"]
        assert select["selected"] == (decision["selected"] if arm == "choice" else arm)
        assert (rec["files"].get("question/proposed.eqg")) == item["marks"]
        for attr, subject in (("crops", obs.cuts), ("proposed", obs.marks)):
            if subject is not None:
                g = assets[f"question/{attr}.eqg"]
                assert reading.restore({"glyphs.eqg": g}) == subject
        assert c.digest(assets["question/plane.png"]) == c.digest(
            reading.png(obs.inspection.capture.plane)
        )
    else:
        assert not turn.optics
    logged = output.archive(zipout, seen, turn.result.answer)
    assert (
        logged["marks"] == rec["files"]["decisions.eqg"]
        and logged["packet"] == rec["files"]["answer.eqg"]
    )
    return dict(
        limit=item["limit"],
        seconds=used,
        position=turn.result.prompt_positions,
        plan=select,
        eye_s=rec.get("optics", {}).get("question", {}).get("seconds", 0),
        files=rec["files"],
        **logged,
    )


def panel(readers, cases, folder):
    rows = []
    t = device.tick()
    seen = set()
    with ZipFile(folder / "replies.zip", "x") as z:
        for j, case in enumerate(cases):
            item, decision, _ = case
            hop = j % len(ORDER)
            order = ORDER[hop:] + ORDER[:hop]
            calls = {arm: trace_case(readers[arm], arm, case, z, seen) for arm in order}
            rows.append(
                dict(
                    id=item["id"],
                    group=item["group"],
                    view=item["view"],
                    frame=item["frame"],
                    decision=decision["selected"],
                    sequence=order,
                    calls=calls,
                )
            )
            if not (j + 1) % 8:
                print(j + 1, round(device.tick() - t, 2), flush=True)
    raw = c.rows(folder / "outputs.jsonl.gz", rows)
    assert list(c.consume(folder / "outputs.jsonl.gz", raw)) == same(rows)
    with ZipFile(folder / "replies.zip") as z:
        touched = set()
        for row in list(c.consume(folder / "outputs.jsonl.gz", raw)):
            for v in row["calls"].values():
                output.replay(z, v, touched)
        assert touched == seen
    return dict(
        calls=len(rows) * len(ORDER),
        replies=c.sha(folder / "replies.zip"),
        results=raw,
        opening_s=device.tick() - t,
    )


def collect(pin, grade, protocol):
    start = c.start()
    cv2.setNumThreads(1)
    if any(f.exists() for f in [OUT, PUB, SEAL]):
        raise FileExistsError(SEAL)
    c.check(PRE, protocol)
    locked = closure.verified(HELD, pin)
    previous = c.read(E / "result.json", grade)
    assert previous["freeze"] == pin
    cases, selector = inputs(locked)
    files = {
        **previous["bindings"],
        str(PRE): protocol,
        str(E / "result.json"): grade,
        str(c.E / "predict.json"): START,
        **c.pins(CODE),
    }
    c.verify(files)
    with TemporaryDirectory(dir=W) as d:
        run = Path(d) / "api"
        run.mkdir()
        show = Path(d) / "demo"
        show.mkdir()
        with api.open_reader(
            device="0",
            model="predict",
            replay=True,
            expected=c.read(c.E / "predict.json", START)["weights"],
        ) as owner:
            readings = variants(owner.model, selector)
            count = panel(readings, cases, run)
            demos = live_examples.exercise(readings, show, PRE)
            peak = torch.cuda.max_memory_allocated()
            if peak > 19 << 30:
                raise MemoryError("GPU limit")
        c.verify(files)
        assert c.sha(closure.path(HELD)) == pin
        run.rename(OUT)
        show.rename(PUB)
    print(
        c.save(
            SEAL,
            dict(
                freeze=pin,
                bindings=files,
                answers=count,
                demonstrations=demos,
                hardware=owner.model.about,
                peak=peak,
                cost=c.cost(start),
            ),
        )
    )


def equal(a, b):
    return all(a[k] == b[k] for k in ("record", "packet", "marks"))


def grade(pin):
    start = c.start()
    if RESULT.exists():
        raise FileExistsError(RESULT)
    count = c.read(SEAL, pin)
    c.verify(count["bindings"])
    primary = closure.verified(HELD, count["freeze"])
    decisions = c.read(learn.ASSIGNMENT, primary["choices"])
    published = learn.matrix(primary)
    tests, _ = inputs(primary)
    with ZipFile(c.check(OUT / "replies.zip", count["answers"]["replies"])) as z:
        rows = list(c.consume(OUT / "outputs.jsonl.gz", count["answers"]["results"]))
        seen = set()
        for r, (item, decision, _) in zip(rows, tests, strict=True):
            assert (r["id"], r["view"], r["frame"], r["decision"]) == (
                item["id"],
                item["view"],
                item["frame"],
                decision["selected"],
            )
            for mode in ORDER:
                output.replay(z, r["calls"][mode], seen)
        assert len(seen) == len(z.namelist())
    refs = learn.reference(s.TEST, decisions["panel"], primary)

    def summary(parts, arm):
        attempts = [r["calls"][arm] for r in parts]
        hit = [
            learn.assess(r["group"], a, refs[r["id"]])["hit"]
            for r, a in zip(parts, attempts, strict=True)
        ]
        joint = 0
        for i in range(0, len(hit), 2):
            assert parts[i]["id"] == parts[i + 1]["id"] and [
                parts[i]["view"],
                parts[i + 1]["view"],
            ] == list(frames.VIEWS)
            joint += int(hit[i] and hit[i + 1])
        outcomes = []
        for a, r in zip(attempts, parts, strict=True):
            b = published[a["plan"]["selected"]][closure.key(r)]
            assert (
                b["effective"] == a["plan"]["used"]
                and b["fallback"] == a["plan"]["fallback"]
            )
            outcomes.append(equal(a, b))
        return dict(
            n=len(hit),
            hit=sum(map(int, hit)),
            joint=joint,
            batch_same=sum(outcomes),
            route=Counter(a["plan"]["used"] for a in attempts),
            stops=Counter(a["record"]["stop"] for a in attempts),
            seconds=float(sum(a["seconds"] for a in attempts)),
            median_s=float(np.median([a["seconds"] for a in attempts])),
            eye_seconds=sum(a["eye_s"] for a in attempts),
            positions=sum(a["position"] for a in attempts),
        )

    groups = {
        g: {
            m: summary([r for r in rows if g == "all" or g == r["group"]], m)
            for m in ORDER
        }
        for g in ("all", *s.GROUPS)
    }
    stable = sum(equal(x["calls"]["off"], x["calls"]["photo"]) for x in rows)
    print(
        "individual",
        c.save(
            RESULT,
            dict(
                source=pin,
                stable=stable,
                n=len(rows),
                unchanged=stable == len(rows),
                groups=groups,
                cost=c.cost(start),
            ),
        ),
        stable,
        flush=True,
    )


if __name__ == "__main__":
    {"emit": collect, "grade": grade}[sys.argv[1]](*sys.argv[2:])
