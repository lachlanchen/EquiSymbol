"""Verify the original source bank without opening questions or accepted answers."""

from pathlib import Path
from research.screen_glass import study as g
from research.screen_glass.study import s, c

R = Path("research/source_cuts")
A = c.BASE / "source-cuts"
W = c.HOME / "source-cuts"
RULE = "493111486993cff06d0ae0f19719c4a37930eb920a967b6c91682b0db23c18b8"
PREVIOUS = "fe09b14cef301408b538779ca18634cc0b5b19b37adeb31b2aa882731edcb7d6"


def path(k):
    return A / (k + ".json")


def begin(k, gpu=False):
    assert not path(k).exists()
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    c.check(A / "protocol.md", RULE)
    return s.begin(
        "cut-" + k,
        A / "protocol.md",
        *sorted(R.glob("*.py")),
        "equisymbol/camera_intervals.py",
        g.receipt("recount"),
        *(
            g.R / q
            for q in (
                "seal.py",
                "collect.py",
                "grade.py",
                "recount.py",
                "glass.py",
                "panels.py",
                "study.py",
            )
        ),
        gpu=gpu,
    )


def read(k, h):
    a = c.read(path(k), h)
    assert a["stage"] == k and a["bindings"][str(A / "protocol.md")] == RULE
    c.verify(a["bindings"])
    return a


def emit(k, t, b, **kw):
    c.verify(b)
    print(
        k, c.save(path(k), dict(stage=k, cost=c.cost(t), bindings=b, **kw)), flush=True
    )


def previous():
    proof = g.read("recount", PREVIOUS)
    assert proof["matched"]
    report = g.read("result", proof["result"])
    closed = g.read("seal", report["seal"])
    assert closed["documents"] == 64
    return report, closed, g.read("panels", closed["panel"])


def rows(record):
    return c.consume(W / "outputs.gz", record["files"]["outputs.gz"])
