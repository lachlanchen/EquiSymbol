"""Table reading on authentic bilingual directories with replayable inputs."""

import os
import shutil
from pathlib import Path
import json
import gzip

from research.visual_dialogue import common as c

R = Path("research/reading_tables")
E = Path("equisymbol/reading_tables")
A = c.BASE / "reading-tables"
W = c.HOME / "reading-tables"
WEIGHTS = Path("models/reading-tables")
PLAN = "00e3322c468902400dc6149d3617bd984492ea1efdf5f99c10da37d39bd3d306"
LANG = ("en", "tc")
PARTS = ("dev", "reserve")
ROLES = ("name", "address", "local", "office", "reference", "hours")
CELLS = ("reference", "name", "address", "hours", "office", "local")


def path(stage):
    assert stage.isidentifier()
    return A / (stage + ".json")


def read(stage, pin, verify=True):
    prev = c.read(path(stage), pin)
    assert (
        prev["stage"] == stage
        and prev["verified"]
        and prev["bindings"][str(A / "protocol.md")] == PLAN
    )
    if verify:
        c.verify(prev["bindings"])
        for name, value in prev["files"].items():
            c.check(W / name, value)
    return prev


def lines(name, receipt=None):
    f = W / name
    if receipt is not None:
        c.check(f, receipt["files"][name])
    with gzip.open(f, "rt", encoding="utf8") as handle:
        return [json.loads(line) for line in handle]


def begin(stage, extra, prior=None, pin=None):
    clock = c.start()
    os.umask(0o077)
    assert (
        len(os.sched_getaffinity(0)) == 1
        and int(c.cost(clock)["memory.max"]) <= 16 << 30
    )
    W.mkdir(mode=0o700, exist_ok=True)
    assert (
        not path(stage).exists() and not W.is_symlink() and not W.stat().st_mode & 0o077
    )
    code = [
        R / "__init__.py",
        R / "study.py",
        "research/visual_dialogue/common.py",
        c.check(A / "protocol.md", PLAN),
        *extra,
    ]
    parent = None
    if prior:
        parent = read(prior, pin)
        code.append(path(prior))
    return clock, c.pins(code), parent


def inventory(files):
    return {str(f.relative_to(W)): c.sha(f) for f in files}


def finish(stage, clock, b, files, **info):
    c.verify(b)
    used = c.cost(clock)
    size = sum(f.stat().st_size for f in W.rglob("*") if f.is_file())
    assert (
        used["wall_s"] < 7200
        and used["memory.swap.peak"] == "0"
        and size < 6 << 30
        and shutil.disk_usage(".").free > 48 << 30
    )
    rec = dict(
        verified=True,
        stage=stage,
        bindings=b,
        files=files,
        storage=size,
        cost=used,
        **info,
    )
    print(stage, c.save(path(stage), rec), flush=True)
