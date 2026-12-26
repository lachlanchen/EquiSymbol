"""Replay of real requests on the public interface. Only aggregates leave the machine."""

import os
from pathlib import Path
from research.visual_dialogue import common as c


L = Path("ilm-passage-files.txt")
A = c.BASE / "passage"
W = c.HOME / "passage"
DEST = W / "issued"
R = Path("research/passage")
PLAN = "f1f812d73f6af30d648f8067c364b918a3ad49fc09317b87daf8840f959fe386"


def path(k):
    return A / (k + ".json")


def begin(k, gpu):
    tick = c.start()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(tick)["memory.max"]) <= (20 if gpu else 12) << 30
    c.check(A / "protocol.md", PLAN)
    if path(k).exists():
        raise FileExistsError(path(k))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_mode & 0o077:
        raise PermissionError("Private records required")
    return tick


def publish(k, tick, b, **extra):
    c.verify(b)
    assert b[str(A / "protocol.md")] == PLAN
    token = c.save(path(k), dict(stage=k, bindings=b, cost=c.cost(tick), **extra))
    print(k, token, flush=True)
