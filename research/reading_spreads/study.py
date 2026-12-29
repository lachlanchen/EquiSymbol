"""Files in W are private. Never accept holdings without their hashes."""

import os
from pathlib import Path
from research.long_documents import study as d
from research.visual_dialogue import common as c

W = c.HOME / "reading-spreads"
A = c.BASE / "reading-spreads"
R = Path("research/reading_spreads")
S = d.S
PLAN = "2cfbf4a9aee0661772d6e8801f1c0eaec01aaabef1ca819ff3f0d018f3be8823"
SEED = 512290
SINGLE = "7358a2be5c2f65123ffa78ddd14207f4a8d8d57b376f834f7c114f17252225c8"
ENCODERS = ("picture", "typed")
SELECTION = tuple(
    f"{k}_{method}" for k in ENCODERS for method in ("one", "two", "pair")
)
CONTROLS = ("both", "left", "right", "replace_first", "replace_second")
ALL = SELECTION + CONTROLS
INPUTS = "requests.gz"
ADDRESSES = "addresses.gz"


def path(name):
    return A / (name + ".json")


def begin(stage, *paths, gpu=False):
    tick = c.start()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(tick)["memory.max"]) <= (20 if gpu else 11) << 30
    W.mkdir(exist_ok=True, mode=0o700)
    assert (
        W.stat().st_uid == os.getuid()
        and not W.is_symlink()
        and not W.stat().st_mode & 0o077
    )
    if path(stage).exists():
        raise FileExistsError(path(stage))
    return tick, c.pins(
        (R / "study.py", R / "__init__.py", c.check(A / "protocol.md", PLAN), *paths)
    )


def read(stage, pin):
    info = c.read(path(stage), pin)
    assert info["stage"] == stage and info["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(info["bindings"])
    return info


def publish(stage, start, bindings, **data):
    c.verify(bindings)
    sha = c.save(
        path(stage), dict(stage=stage, cost=c.cost(start), bindings=bindings, **data)
    )
    print(stage, sha, flush=True)


def file(info, name):
    return c.check(W / name, info["files"][name])


def rows(info, name):
    return list(c.consume(W / name, info["files"][name]))


def roster(info):
    out = rows(info, INPUTS)
    assert len(out) == info["documents"]
    assert [u["group"] for u in out] == list(range(len(out)))
    assert len({r["row"] for job in out for r in job["questions"]}) == info["questions"]
    return out
