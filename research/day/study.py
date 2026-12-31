"""The public file holds hashes and source addresses. Benchmark replies stay private."""

from pathlib import Path
import os
from research.visual_dialogue import common as c

RULE = "a6ed515514a6e5cc371a43845d11c6d61a056f569201a5a5944d450d80409e08"
BASE = c.BASE / "day"
WORK = c.HOME / "day"
ROOT = Path("research/day")
CODE = Path("equisymbol/day")
OLD = Path("evidence/dialogue-stage-v1/sources.json")
SOURCE = "2264b4f43a4d95c5043f97e832fedab9e6159b04ce5a2a690c9e14b8c68f0c2c"
PUBLIC = Path(".local/public-qa-v1")
EVAL = PUBLIC / "ifeval/instruction_following_eval"
QUESTIONS = EVAL / "data/input_data.jsonl"
OUT = "office"
SEED = 20261231
PREVIOUS = c.BASE / "viewer/reports"
MATERIAL = c.BASE / "document-desk/sources"


def file(stage):
    return BASE / (stage + ".json")


def read(stage, pin):
    doc = c.read(file(stage), pin)
    c.verify(doc["bindings"])
    assert doc["stage"] == stage and doc["bindings"][str(BASE / "protocol.md")] == RULE
    return doc


def begin(stage, *more):
    os.umask(0o077)
    t = c.start()
    assert int(c.cost(t)["memory.max"]) <= 20 << 30 and not file(stage).exists()
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        WORK.stat().st_uid == os.getuid()
        and not WORK.is_symlink()
        and not WORK.stat().st_mode & 0o077
    )
    return t, c.pins(
        [
            c.check(BASE / "protocol.md", RULE),
            ROOT / "__init__.py",
            ROOT / "study.py",
            "research/visual_dialogue/common.py",
            *more,
        ]
    )


def end(stage, t, b, **extras):
    c.verify(b)
    data = c.cost(t)
    assert int(data["memory.swap.peak"]) == 0
    private = sum(p.stat().st_size for p in WORK.rglob("*") if p.is_file())
    if private > 2 << 30:
        raise MemoryError("Private output budget")
    pin = c.save(
        file(stage),
        dict(stage=stage, cost=data, accounted_bytes=private, bindings=b, **extras),
    )
    read(stage, pin)
    print(stage, pin, flush=True)


def next_stage(stage, step, pin, *paths):
    return begin(stage, *paths, c.check(file(step), pin))


def office():
    from .tasks import QA, POSTERS, TEXT
    from ..page_view.automatic import cases

    for name, key, thread in QA:
        pic = None
        if key in TEXT:
            pic = TEXT[key]
        if key in POSTERS:
            pic = BASE / (key + ".png")
        yield name, pic, thread
    rows = cases()[:21]
    assert len(rows) == 21 and len(set(x[0] for x in rows)) == 21
    for i, (name, pic, q, expected) in enumerate(rows):
        assert pic.is_file()
        if i < 9:
            old = c.BASE / "reading-switch/examples" / name
        else:
            old = PREVIOUS / name
        yield (
            name,
            pic,
            dict(expected=expected, question=q, record=old / "reading.json"),
        )


def population():
    old = c.read(OLD, SOURCE)
    assert old["ifeval_revision"] == "e6890f85757dd84e27ca6df2dd30651dafad28e0"
    assert len(old["ifeval_ids"]) == 64
    for k, p in old["reference_code"].items():
        c.check(EVAL / k, p)
    import json

    data = list(
        map(
            json.loads,
            c.check(QUESTIONS, old["original_ifeval"]).read_bytes().splitlines(),
        )
    )
    assert len(data) == 541
    seen = {a["prompt"] for a in data if "ifeval/" + str(a["key"]) in old["ifeval_ids"]}
    chosen = []
    for a in sorted(data, key=lambda r: c.digest("day-reading-v1/" + str(r["key"]))):
        if a["prompt"] in seen:
            continue
        seen.add(a["prompt"])
        chosen.append(a)
        if len(chosen) == 96:
            break
    assert len(chosen) == 96 and chosen[40]["key"] == 2292
    return [a for a in chosen if a["key"] != 2292]


def current(pin):
    info = read("inputs", pin)
    assert c.sha(ROOT / "tasks.py") == info["office"]
    x = population()
    assert info["tasks"] == [
        dict(key=v["key"], prompt=c.digest(v["prompt"])) for v in x
    ]
    return x
