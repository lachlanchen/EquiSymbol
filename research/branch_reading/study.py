"""Optical choices with no access from an answer to a different answer."""

from pathlib import Path
from research.whole_intervals import study as old
from research.whole_intervals.study import c, s, source as source

R = Path("research/branch_reading")
S = Path("equisymbol/branches")
A = c.BASE / "branch-reading"
W = c.HOME / "branch-reading"
RULE = "cd267aaf84866fd4d5b972054ed2a1069a27b85a810fd96312c57aa5d4282dc5"
WHOLE = "c39eee8d7a4e18d760a48035a3071a661d9226670cf59800399910c4fe8f6aa6"
PROOF = "fac0c6b6b59161e4b3b20ab7e10f84b65b98f65a1e02c8148e828125a8d1df3f"
SEED = 512052
CONDITIONS = ("shared", "full")


def path(key):
    return A / (key + ".json")


def begin(key, *parts, gpu=False):
    assert not path(key).exists()
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_mode & 0o077:
        raise PermissionError(W)
    c.check(A / "protocol.md", RULE)
    return s.begin(
        "branches-" + key,
        A / "protocol.md",
        R / "__init__.py",
        R / "study.py",
        old.R / "study.py",
        *parts,
        gpu=gpu,
    )


def read(key, pin):
    x = c.read(path(key), pin)
    assert (
        len(pin) == 64
        and x["stage"] == key
        and x["bindings"][str(A / "protocol.md")] == RULE
    )
    c.verify(x["bindings"])
    return x


def emit(key, t, b, **kw):
    c.verify(b)
    print(
        key,
        c.save(path(key), dict(stage=key, bindings=b, cost=c.cost(t), **kw)),
        flush=True,
    )


def optical():
    return s.load("scan", old.OPTICS)


def prior():
    record = old.read("whole", WHOLE)
    assert old.read("recount", PROOF)["matched"]
    return record


def model_files():
    return [
        S / "__init__.py",
        S / "optics.py",
        S / "network.py",
        s.R / "weights.py",
        s.S / "eye.py",
        s.S / "context.py",
        s.S / "camera.py",
        s.S / "interval.py",
        s.S / "answer.py",
        s.EYE,
        old.path("whole"),
        old.path("recount"),
    ]
