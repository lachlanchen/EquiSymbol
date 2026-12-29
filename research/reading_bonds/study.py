"""Source and checkpoint ledger for a distribution over printed answers."""

import os
from pathlib import Path
from research.document_eye import pathways as paths
from research.page_vision import study as photos
from research.page_vision.study import z, c, ENERGY as ENERGY

A = c.BASE / "reading-bonds"
W = c.HOME / "reading-bonds"
R = Path("research/reading_bonds")
S = z.S
PLAN = "dd13498dcc43dd7ed6aaa963d208065998b8a467b1abc27245fa6c4eca41afe1"
FIELD = "974809b8c51ce2dbb197a89b1163136e4364e5ad2911ec2a58d159fcc3c22d2e"
ROSTER = "6a78dfda7c76ae7a40c52ce0299618787e8b4a86173b5a987ef95852eff5a630"
ARMS = ("independent", "coupled")
SETS = photos.SETS
SEED = 612337


def path(k):
    return A / (k + ".json")


def start(stage, *extra, gpu=False):
    tick = c.start()
    os.umask(0o077)
    assert not path(stage).exists()
    W.mkdir(parents=True, mode=0o700, exist_ok=True)
    assert (
        not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
    )
    assert int(c.cost(tick)["memory.max"]) <= (20 if gpu else 11) << 30
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    files = [
        R / "__init__.py",
        R / "study.py",
        c.check(A / "protocol.md", PLAN),
        S / "bonds.py",
        S / "bonds.cpp",
        S / "connected.py",
        S / "overlap.py",
        S / "reader.py",
        S / "observe.py",
        R / "quadrature.py",
        path("quadrature"),
        photos.R / "study.py",
        c.check(photos.path("reservation"), ROSTER),
        *paths.primary(),
        z.R / "study.py",
        z.R / "streams.py",
        z.R / "atlas.py",
        z.R / "pathways.py",
        z.R / "correspond.py",
        z.path("preflight"),
        c.check(z.path("field"), FIELD),
        *extra,
    ]
    return tick, c.common() | c.pins(files)


def read(stage, pin):
    d = c.read(path(stage), pin)
    assert d["stage"] == stage and d["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(d["bindings"])
    return d


def finish(stage, t, b, **fields):
    c.verify(b)
    pin = c.save(path(stage), dict(stage=stage, cost=c.cost(t), bindings=b, **fields))
    read(stage, pin)
    print(stage, pin, flush=True)


def file(d, k):
    return c.check(W / k, d["files"][k])


def rows(d, k):
    return c.consume(W / k, d["files"][k])


def sources():
    old = z.read("field", FIELD)
    config = z.read("preflight", old["preflight"])
    assert old["streams"] == config["streams"]
    assert config["discarded"] and not config["compact"]
    assert old["steps"] == sum(config["steps"]) == 16374 and old["seed"] == z.SEED
    assert old["initial"] == config["initial"]
    roster = photos.record("reservation", ROSTER)
    assert roster["training_checked"] == 11105 and roster["streams"] == old["streams"]
    return old, config, roster


def training():
    return [
        R / "learn.py",
        z.R / "preflight.py",
        z.R / "update.py",
        z.S / "retina.py",
        *paths.BOARD,
    ]
