"""One choice per photographed question, two ways of computing each choice."""

from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.reading_paths import study as p
from research.long_documents import study as d

R = Path("research/candidate_budget")
S = p.S
A = c.BASE / "candidate-budget"
W = c.HOME / "candidate-budget"
PLAN = "f7bfa42892af96c1315dfa5b0f08b4ee695fe17d5b33708de1511935ee8b21e4"
BASELINE = "46d46809509746a20e083cc33fb66cf1134a4c0fa99e03c5f465c0fc20c22aba"
SEED = 30270104
ARMS = ("bounded", "read", "first", "displaced")


def path(stage):
    return A / (stage + ".json")


def begin(stage, *other, gpu=False):
    start = c.start()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(start)["memory.max"]) <= (20 if gpu else 11) << 30
    if path(stage).exists():
        raise FileExistsError(path(stage))
    W.mkdir(exist_ok=True, parents=True, mode=0o700)
    assert (
        W.stat().st_uid == os.getuid()
        and not W.is_symlink()
        and not W.stat().st_mode & 0o077
    )
    return start, c.common() | c.pins(
        (
            R / "__init__.py",
            R / "study.py",
            c.check(A / "protocol.md", PLAN),
            p.R / "study.py",
            d.R / "study.py",
            *other,
        )
    )


def publish(stage, start, bind, **fields):
    c.verify(bind)
    print(
        stage,
        c.save(
            path(stage), dict(stage=stage, bindings=bind, cost=c.cost(start), **fields)
        ),
        flush=True,
    )


def read(stage, pin):
    r = c.read(path(stage), pin)
    assert r["stage"] == stage and r["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(r["bindings"])
    return r


def file(r, name):
    return c.check(W / name, r["files"][name])


def rows(r, name):
    return list(c.consume(W / name, r["files"][name]))
