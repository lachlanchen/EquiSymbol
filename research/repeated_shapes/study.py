"""Bindings for one CPU study with frozen learned readers."""

import os
from pathlib import Path

from research.ink_pressure import study as ph
from research.visual_dialogue import common as c

NAME = "repeated-shapes"
R = Path("research/repeated_shapes")
A, W = c.BASE / NAME, c.HOME / NAME
PLAN = "801ba23bf79328453f1fce4820ab378fe0f86e8334798991b93151f9d38b0a8f"
PREFIX = "528cceea94b549fffdae9138fef0095981a2d06c35c80a0e51f96c07203e9098"
EARLIER = "f56e35575234e988fcb475af62a6f4ab59b75bf5b0ede4b77fbaa6084933e508"
SEED = 30270428
SESSIONS = ("local", "shared", "shift")


def path(stage):
    return A / (stage + ".json")


def begin(stage, *more):
    t = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= 10 << 30
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in ("-1", "")
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert W.is_dir() and W.stat().st_uid == os.getuid()
    assert not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    b = c.pins(
        [
            R / "__init__.py",
            R / "study.py",
            ph.R / "study.py",
            "research/visual_dialogue/common.py",
            c.check(A / "protocol.md", PLAN),
            c.check(ph.path("population"), PREFIX),
            c.check(c.BASE / "local-glance/identity.json", EARLIER),
            *more,
        ]
    )
    return t, b


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert (
        d["stage"] == stage
        and d["verified"]
        and d["bindings"][str(A / "protocol.md")] == PLAN
    )
    c.verify(d["bindings"])
    return d


def finish(stage, t, b, **values):
    c.verify(b)
    cost = c.cost(t)
    storage = sum(p.stat().st_size for p in W.rglob("*") if p.is_file())
    assert storage < 2 << 30 and cost["wall_s"] < 2700
    assert cost["memory.swap.peak"] == "0"
    out = c.save(
        path(stage),
        dict(
            stage=stage, bindings=b, cost=cost, storage=storage, verified=True, **values
        ),
    )
    read(stage, out)
    print(stage, out, flush=True)


def file(doc, k):
    return c.check(W / k, doc["files"][k])


def rows(doc, k):
    return c.consume(W / k, doc["files"][k])
