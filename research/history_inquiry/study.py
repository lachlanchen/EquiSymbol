"""Separate public checks and private licensed observations."""

from pathlib import Path
import os

from research.visual_dialogue import common as c

A = c.BASE / "history-inquiry"
W = c.HOME / "history-inquiry"
R = Path("research/history_inquiry")
S = Path("equisymbol/document_eye")
PLAN = "c09282f49358597fbeda5bb4636314d4c02305edc52d55413021e19d600b4d69"
N = 24
BOOKS = ("evolution-2", "evolution-supplement")
SEED = 512188
ARMS = ("heading", "context", "joint", "pictured", "given", "exchanged")
RANK = ARMS[:4]
PRETTY = ("named",) + ARMS


def path(stage):
    return A / (stage + ".json")


def begin(stage, *sources, gpu=False):
    start = c.start()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(start)["memory.max"]) <= (20 if gpu else 11) << 30
    if path(stage).exists():
        raise FileExistsError(path(stage))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert not W.is_symlink() and not W.stat().st_mode & 0o077
    return start, c.pins(
        (c.check(A / "protocol.md", PLAN), R / "study.py", R / "__init__.py", *sources)
    )


def publish(stage, tick, bindings, **fields):
    c.verify(bindings)
    pin = c.save(
        path(stage), dict(stage=stage, cost=c.cost(tick), bindings=bindings, **fields)
    )
    print(stage, pin, flush=True)


def read(stage, pin):
    r = c.read(path(stage), pin)
    assert r["stage"] == stage and r["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(r["bindings"])
    return r


def file(report, key):
    return c.check(W / key, report["files"][key])


def rows(report, key):
    return list(c.consume(W / key, report["files"][key]))
