"""Only counts, checksums, paired effects and resource measurements are public."""

from pathlib import Path
import os

from research.reading_glance import study as g
from research.reading_glance.study import c, z

W = c.HOME / "reading-trace"
A = c.BASE / "reading-trace"
R = Path("research/reading_trace")
RULE = "a92b2a8b83087bd819ab8d06cede60735093691e885497ce394750e8dff1c6a4"
WRITERS = ("wide", "guided")
WAYS = ("normal", "other_q", "uniform")
ROWS = "alignments.gz"
INK = "matches.zip"
SCORES = "addresses.gz"
SEED = 512062


def path(stage):
    return A / (stage + ".json")


def start(stage, *additional):
    assert not path(stage).exists()
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and W.stat().st_mode & 0o077 == 0
    )
    lean = Path("research/formal/ReadingTrace.lean")
    c.check(lean, c.read(path("kernel"))["modules"][str(lean)]["source"])
    c.check(A / "protocol.md", RULE)
    return g.start(
        "trace-" + stage,
        lean,
        path("kernel"),
        A / "protocol.md",
        R / "__init__.py",
        R / "study.py",
        z.S / "alignment.py",
        z.path("package"),
        g.path("seal"),
        g.path("generate"),
        g.R / "grade.py",
        z.R / "grade.py",
        z.S / "answer.py",
        *additional,
    )


def read(stage, pin):
    assert len(pin) == 64
    r = c.read(path(stage), pin)
    assert r["stage"] == stage and r["bindings"][str(A / "protocol.md")] == RULE
    c.verify(r["bindings"])
    for key, value in r.get("files", {}).items():
        c.check(W / key, value)
    return r


def publish(stage, tick, bound, **values):
    c.verify(bound)
    pin = c.save(
        path(stage), dict(stage=stage, bindings=bound, cost=c.cost(tick), **values)
    )
    read(stage, pin)
    print(stage, pin, flush=True)
