"""Bindings shared by the three private visual reading studies."""

from pathlib import Path
from research.ink_span import lease
from research.united_reading import study as u
from research.united_reading.study import b as b, w as w, c, s

R = Path("research/reading_cycle")
A = c.BASE / "reading-cycle"
W = c.HOME / "reading-cycle"
RULE = "d313345c1d5b01379b0a2068c83f30a014f6876985aa8499f3669d7fd01f5e56"
SEED = 512056
STUDENTS = ("labels", "mean", "cycle")
ARMS = ("transfer", *STUDENTS)


def path(k):
    return A / (k + ".json")


def begin(k, *parts, gpu=False, vl=False):
    assert not path(k).exists()
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_mode & 0o077:
        raise PermissionError(W)
    c.check(A / "protocol.md", RULE)
    fn = lease.begin if vl else s.begin
    return fn(
        "cycle-" + k,
        A / "protocol.md",
        R / "__init__.py",
        R / "study.py",
        u.R / "study.py",
        b.R / "study.py",
        w.R / "study.py",
        *parts,
        gpu=gpu,
    )


def read(k, pin):
    assert len(pin) == 64
    row = c.read(path(k), pin)
    assert row["stage"] == k and row["bindings"][str(A / "protocol.md")] == RULE
    c.verify(row["bindings"])
    return row


def emit(k, t, bound, **details):
    c.verify(bound)
    print(
        k,
        c.save(path(k), dict(stage=k, bindings=bound, cost=c.cost(t), **details)),
        flush=True,
    )
