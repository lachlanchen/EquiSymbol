"""Private source material and externally checkable release boundaries."""

from pathlib import Path

from research.reading_on import study as parent
from research.united_reading.study import c, s
from . import fetch

A = c.BASE / "document-eye"
W = fetch.W
R = Path("research/document_eye")
S = Path("equisymbol/document_eye")
RULE = "e14de8dc12dd6d4ddbf5b365f450e72f21a4dae96e5347b1fbe6692049b0f3e3"
SEED = 512060


def path(key):
    return A / (key + ".json")


def begin(key, *items, gpu=False):
    assert not path(key).exists()
    if W.is_symlink() or W.stat().st_mode & 0o077:
        raise PermissionError(W)
    c.check(A / "protocol.md", RULE)
    return s.begin(
        "document-" + key,
        A / "protocol.md",
        R / "__init__.py",
        R / "study.py",
        R / "fetch.py",
        parent.R / "study.py",
        *items,
        gpu=gpu,
    )


def read(key, pin):
    assert len(pin) == 64
    body = c.read(path(key), pin)
    assert body["stage"] == key and body["bindings"][str(A / "protocol.md")] == RULE
    c.verify(body["bindings"])
    return body


def publish(key, t, pins, **fields):
    c.verify(pins)
    print(
        key,
        c.save(path(key), dict(stage=key, bindings=pins, cost=c.cost(t), **fields)),
        flush=True,
    )


def source(pin):
    assert fetch.ARCHIVE.stat().st_size == fetch.SIZE
    return c.check(fetch.ARCHIVE, pin)


def file(record, name):
    return c.check(W / name, record["files"][name])


def lines(record, name):
    return c.consume(W / name, record["files"][name])
