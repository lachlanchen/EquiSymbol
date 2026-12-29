"""Local-only articles and their measurements."""

from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.reading_paths import study as p
from research.long_documents import study as d

R = Path("research/reading_evidence")
S = p.S
A = c.BASE / "reading-evidence"
W = c.HOME / "reading-evidence"
PLAN = "44f803c174807be36f65b0828770ed8151e874750e1e809df80b632c0444399f"
BOOKS = "a88b22a2322f1e8c7821953a3037c3f140085e4d8649b45d6fe8c001f7d86703"
PDFS = "7358a2be5c2f65123ffa78ddd14207f4a8d8d57b376f834f7c114f17252225c8"
SEED = 512137
ARMS = ("first", "read", "rotated", "flat")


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
