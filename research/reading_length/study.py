"""One frozen reading body. No original data or weights leave this workstation."""

from pathlib import Path
from research.reading_on import study as o, course
from research.united_reading import study as u
from research.united_reading.study import s, w as w, b as b, c

A = c.BASE / "reading-length"
W = c.HOME / "reading-length"
R = Path("research/reading_length")
S = Path("equisymbol/reading_length")

RULE = "e13e018e20c5300778e5894d6cb5a45cdc8ec3fd887bf58ed944ae7ed6f1e520"
FITS = ("length", "single")
SEED = 512059


def path(key):
    return A / (key + ".json")


def begin(key, *parts, gpu=False):
    assert not path(key).exists()
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_mode & 0o077:
        raise PermissionError(W)
    c.check(A / "protocol.md", RULE)
    return s.begin(
        "length-" + key,
        A / "protocol.md",
        R / "study.py",
        R / "__init__.py",
        u.R / "study.py",
        o.R / "study.py",
        o.A / "protocol.md",
        b.R / "study.py",
        w.R / "study.py",
        *parts,
        gpu=gpu,
    )


def read(key, pin):
    assert len(pin) == 64
    item = c.read(path(key), pin)
    assert item["stage"] == key and item["bindings"][str(A / "protocol.md")] == RULE
    c.verify(item["bindings"])
    return item


def publish(key, t, bound, **extra):
    c.verify(bound)
    print(
        key,
        c.save(path(key), dict(stage=key, cost=c.cost(t), bindings=bound, **extra)),
        flush=True,
    )


def file(record, name):
    return c.check(W / name, record["files"][name])


def content(record, name):
    return c.consume(W / name, record["files"][name])


SOURCES = (
    *course.SOURCES,
    *(S / (n + ".py") for n in ("__init__", "model", "law", "lattice")),
    R / "setup.py",
    o.R / "fit.py",
    o.path("preflight"),
    o.path("follow"),
    path("proof"),
    "research/formal/ReadingLength.lean",
)
