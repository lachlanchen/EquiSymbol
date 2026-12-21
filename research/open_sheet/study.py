"""Immutable evidence chain and question ordering for the shared page reading."""

import os
from pathlib import Path
from collections import defaultdict
from research.visual_dialogue import common as c
from research.reading_field import material, study as d

A = c.BASE / "open-sheet"
W = c.HOME / "open-sheet"
R = Path("research/open_sheet")
FRAMES = W / "output"
RESULT = W / "grades.jsonl.gz"
PLAN = "7eabc2658b7a03ff442b1941d9f50b63699c72273586b983fe4004d7a56dffcd"
PROOF = "66ee2bd21db0751dca2e43eaf1a8c246ceb1272b3cc733f9e5318d285bd26029"
ORIGINAL = "0bd29d02adede705f01a99ad253a33c2cdff1a163ae44b26847cc18a3a6d4bc0"
PREVIOUS = "90b1aa2c8e5336936f2b62aff353a7dd4670574465109fa4c991e4dc5de54ee0"
PRIOR = "8e21767c65e30ee6ae0a646d8d35a40153880b8b304e7c7d5981f9765a384c89"
REFERENCE = "42f1a21c728b6285f7bd6668430fe23f3e484c580a808d39be63f7311d6ce0a7"
SEED = 1200421
BOOT = 10000
PATHS = ("open", "full1280", "full2560")
TIMER = 64
ISOLATE = 16
OUTPUT = ("answers.jsonl.gz", "packets.zip")


def path(name):
    return A / (name + ".json")


def begin(name, gpu=False):
    start = c.start()
    if not gpu and (
        int(c.cost(start)["memory.max"]) > 8 << 30
        or os.getenv("CUDA_VISIBLE_DEVICES", "") not in ("", "-1")
    ):
        raise RuntimeError("CPU stage")
    if path(name).exists():
        raise FileExistsError(path(name))
    c.check(A / "protocol.md", PLAN)
    c.check(path("proof"), PROOF)
    return start


def load(name, pin):
    if not pin:
        raise ValueError("Need an external digest")
    meta = c.read(path(name), pin)
    if (
        meta["stage"] != name
        or meta["bindings"][str(A / "protocol.md")] != PLAN
        or meta["bindings"][str(path("proof"))] != PROOF
    ):
        raise ValueError("Different experiment")
    c.verify(meta["bindings"])
    return meta, meta["bindings"] | {str(path(name)): pin}


def publish(name, start, binding, **values):
    c.verify(binding)
    assert (
        binding[str(A / "protocol.md")] == PLAN and binding[str(path("proof"))] == PROOF
    )
    record = dict(stage=name, cost=c.cost(start), bindings=binding, **values)
    sha = c.save(path(name), record)
    print(name, sha, round(record["cost"]["wall_s"], 3), flush=True)


def rank(h):
    return c.digest(f"open-sheet/{SEED}/" + h)


def order(i):
    if i >= TIMER:
        return PATHS[:1]
    k = i % len(PATHS)
    return PATHS[k:] + PATHS[:k]


def grouping(rows):
    pages = defaultdict(list)
    for i, x in enumerate(rows):
        assert x["index"] == i
        pages[x["rgb"]].append(x)
    for page in pages.values():
        assert len({x["encoded"] for x in page}) == 1
        assert len({tuple(x["size"]) for x in page}) == 1
    return [pages[h] for h in sorted(pages, key=rank)]


def requests():
    d.original(ORIGINAL)
    items = material.roster(ORIGINAL, "transfer")
    pages = grouping(items)
    assert len(items) == len({x["id"] for x in items}) == 2801 and len(pages) == 500
    return items, pages


def output(meta):
    if set(meta["files"]) != set(OUTPUT):
        raise ValueError("Need both output stores")
    results, packets = OUTPUT
    rows = list(c.consume(FRAMES / results, meta["files"][results]))
    assert len(rows) == meta["pages"] == 500
    return rows, c.check(FRAMES / packets, meta["files"][packets])
