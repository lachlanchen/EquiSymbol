"""Authenticated inputs and private outputs for navigation between printed passages."""

from pathlib import Path
import os
from research.reading_on import study as o
from research.reading_on.study import c as c

NAME = "reading-navigation"
A, W = c.BASE / NAME, c.HOME / NAME
R = Path("research/reading_navigation")
PROTOCOL = "f6df1ee5d5ef063c86fe4496aef62aaaadfcf2efdd66abcc8ce6e51d537eb59a"
ROSTER = "ccd9cfd7bffe01673598554953bef02736edd26d4454d5f81afe3ecfe61f23b4"
COUNT = "a66502745d6b4234df44bbb11c9985d73b9037b513c9007873f74e7df2ff2642"
REPLAY = "6e37fefa773086e5416326082328aecba489afe3fd93d8468bf0adb30c838be0"
SEED = 312029
NAMES = ("control", "predict")
PANELS = (*o.PANELS, "further")


def path(key):
    return A / (key + ".json")


def sources():
    roster = o.read("roster", ROSTER)
    assert o.read("recount", REPLAY)["matched"]
    c.check(o.DU, roster["archive"])
    return roster


def begin(stage, *parts, gpu=False):
    tick = c.start()
    assert not path(stage).exists() and len(PROTOCOL) == len(COUNT) == 64
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    os.umask(0o077)
    cost = c.cost(tick)
    assert int(cost["memory.max"]) <= (16 if gpu else 11) << 30
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        not W.is_symlink()
        and os.getuid() == W.stat().st_uid
        and not W.stat().st_mode & 0o077
    )
    prev = A.parent / "reading-scope" / "result.json"
    assert c.read(prev, COUNT)["decision"]["learn"]
    c.check(o.path("recount"), REPLAY)
    c.check(o.path("roster"), ROSTER)
    return tick, c.common() | c.pins(
        [
            c.check(A / "protocol.md", PROTOCOL),
            prev,
            R / "study.py",
            R / "__init__.py",
            o.R / "study.py",
            o.path("roster"),
            o.path("recount"),
            *parts,
        ]
    )


def read(stage, pin):
    result = c.read(path(stage), pin)
    assert (
        result["stage"] == stage
        and result["bindings"][str(A / "protocol.md")] == PROTOCOL
    )
    c.verify(result["bindings"])
    return result


def publish(stage, t, b, **fields):
    c.verify(b)
    pin = c.save(path(stage), dict(stage=stage, cost=c.cost(t), bindings=b, **fields))
    read(stage, pin)
    print(stage, pin, flush=True)


def file(rec, part):
    return c.check(W / part, rec["files"][part])


def records(rec, part):
    return c.consume(W / part, rec["files"][part])
