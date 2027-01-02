"""One directory reading trial in the deployed environment."""

from pathlib import Path
import os
import shutil
from research.visual_dialogue import common as c

R = Path("research/service_rows")
W = c.HOME / "service-rows"
A = c.BASE / "service-rows"
PLAN = "176c047f3c7131c362a1fcd55f66c07ce3fb07251119c45eeb4318f41b6c5aee"
ACTIVE = "20cb86878027487a43a2fd329b45e16d486a3042e16f6be014bfeb9288b99db2"
INSTALLED = c.BASE / "field-studio" / "installed.json"
PANEL = "panel.jsonl.gz"
TASKS = "jobs.jsonl"
RECORDS = "answers.jsonl.gz"
STREAMS = "replies.zip"
PAGES = "captures.json"


def begin(key, prior=None, pin=None, extra=()):
    t = c.start()
    os.umask(0o077)
    assert len(os.sched_getaffinity(0)) == 1 and int(c.cost(t)["memory.max"]) <= 5 << 30
    assert not (A / (key + ".json")).exists()
    W.mkdir(exist_ok=True, mode=0o700)
    assert not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    deps = [
        c.check(A / "protocol.md", PLAN),
        c.check(INSTALLED, ACTIVE),
        R / "__init__.py",
        R / "study.py",
        *extra,
        "research/visual_dialogue/common.py",
        "tools/field_edition.py",
        "tools/ilm-field-studio",
    ]
    parent = None
    if prior:
        p = A / (prior + ".json")
        parent = c.read(p, pin)
        c.verify(parent["bindings"])
        assert parent["verified"] and parent["stage"] == prior
        deps.append(p)
        for name, v in parent["files"].items():
            c.check(W / name, v)
    return t, c.pins(deps), parent


def close(key, t, b, files, **kw):
    c.verify(b)
    used = c.cost(t)
    size = sum(i.stat().st_size for i in W.rglob("*") if i.is_file())
    assert size < 2 << 30 and used["memory.swap.peak"] == "0"
    assert shutil.disk_usage(".").free > 48 << 30 and used["wall_s"] < (
        3600 if key == "emit" else 1200
    )
    print(
        key,
        c.save(
            A / (key + ".json"),
            dict(
                verified=True,
                stage=key,
                bindings=b,
                cost=used,
                files=files,
                storage=size,
                **kw,
            ),
        ),
        flush=True,
    )
