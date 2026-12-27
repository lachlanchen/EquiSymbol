"""Verify the optical release and the independent web implementation."""

from pathlib import Path
import os
from research.point_and_read import study as s
from . import local
from .local import c

A = c.BASE / "atlas-browser"
W = local.W
R = Path("research/atlas_browser")
SITE = local.SITE
RULE = "6f493f65855234dbaf0f1f90e72f760f8e83876637122fb27d514433cda66e98"
DRAFT = "worker.jsonl.gz"
STUDY = [
    R / k
    for k in ("__init__.py", "study.py", "export.py", "local.py", "eye.c", "compile.sh")
]
SOURCES = [SITE / p for p in local.FILES]
ASSETS = [SITE / p for p in local.ASSETS]


def path(k):
    return A / (k + ".json")


def begin(name, *files):
    t = c.start()
    assert not path(name).exists()
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert W.stat().st_mode & 0o077 == 0 and os.environ["CUDA_VISIBLE_DEVICES"] in (
        "",
        "-1",
    )
    assert int(c.cost(t)["memory.max"]) <= 8 << 30
    c.check(A / "protocol.md", RULE)
    return t, c.pins([A / "protocol.md", *STUDY, *SOURCES, *files])


def finish(name, t, b, **values):
    c.verify(b)
    print(
        name,
        c.save(path(name), dict(stage=name, cost=c.cost(t), bindings=b, **values)),
        flush=True,
    )


def read(name, h):
    r = c.read(path(name), h)
    assert r["stage"] == name and r["bindings"][str(A / "protocol.md")] == RULE
    c.verify(r["bindings"])
    return r


def roots(key):
    a = s.read("audit", key)
    r = s.read("result", a["result"])
    z = s.read("sealed", r["sealed"])
    reservation = s.read("reservation", z["reservation"])
    assert a["verified"] and z["verified"]
    return r, z, reservation
