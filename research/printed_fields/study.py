"""Isolate teaching, query and reference data. Receipts contain no book text."""

from pathlib import Path
import os

from research.reading_paths import study as prev
from research.reading_paths.study import c, b, ed

R = Path("research/printed_fields")
S = Path("equisymbol/document_eye")
A = c.BASE / "printed-fields"
W = c.HOME / "printed-fields"
M = Path("models/glyph-stream/printed-fields")
PLAN = "2efb0baa0cddc800abd3ed06d46e4d4d1e5ae50d58a97ecefae7c116bf0ac882"
NAMES = ed.ENGLISH[:3]
RESERVED = "d48a7dcf75a4d8788520d47f8bf4649ef55fc0bf5f67d2a31e2c56a3fdc77e84"
OLD_RANK = "5c64e81cf23093d8e7b0dbb62b06581f4612aae297b8e8ce11748d49b8e79864"
SEED = 512129
TRAIN = "training.gz"
FAMILIES = "keys.gz"
INPUTS = "queries.gz"
VIEWS = "words.zip"


def path(step):
    return A / (step + ".json")


def begin(stage, *files, gpu=False):
    t = c.start()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(t)["memory.max"]) <= (20 if gpu else 11) << 30
    assert tuple(NAMES) == ("ayto", "jin-root", "jin-affix")
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_uid != os.getuid() or W.stat().st_mode & 0o077:
        raise PermissionError("Use a private collection")
    if path(stage).exists():
        raise FileExistsError(stage)
    c.check(A / "protocol.md", PLAN)
    return t, c.common() | c.pins(
        [A / "protocol.md", R / "study.py", R / "__init__.py", *files]
    )


def publish(stage, t, bindings, **kw):
    c.verify(bindings)
    value = dict(stage=stage, cost=c.cost(t), bindings=bindings, **kw)
    print(stage, c.save(path(stage), value), flush=True)


def get(step, pin):
    m = c.read(path(step), pin)
    assert m["stage"] == step and m["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(m["bindings"])
    return m


def private(m, name):
    return c.check(W / name, m["files"][name])


def rows(m, name):
    return list(c.consume(W / name, m["files"][name]))


def history():
    return b.read("editions", prev.VOLUMES), prev.read("roster", RESERVED)


def pdf(key):
    assert key in NAMES
    return ed.book(key)
