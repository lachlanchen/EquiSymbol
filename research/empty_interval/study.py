"""An empty path competes in the same interval distribution."""

from pathlib import Path
from research.whole_intervals import study as w
from research.whole_intervals.study import c, s

R = Path("research/empty_interval")
A = c.BASE / "empty-interval"
W = c.HOME / "empty-interval"
RULE = "6f1bb327ef7999592df29351c3c0682e2857b5057defbdaaebed7b0c2dd8d919"
SEED = 512049
OLD = c.BASE / "visual-evidence/population.json"
BANK = c.HOME / "visual-evidence"
PIN = "56ee7ed383e10c0a12b6befcdd6c2143c2e535b8a9d07be3d7e840d7f0dba9ce"
TRAIN = W / "train.gz"
CAL = W / "calibration.gz"
DEV = W / "dev.gz"
ARMS = ("original", "always", "confidence", "empty", "zero")


def path(k):
    return A / (k + ".json")


def begin(k, *paths, gpu=False):
    assert not path(k).exists()
    W.mkdir(parents=True, mode=0o700, exist_ok=True)
    assert not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    c.check(A / "protocol.md", RULE)
    return s.begin(
        "empty-" + k,
        R / "study.py",
        R / "__init__.py",
        w.R / "study.py",
        OLD,
        A / "protocol.md",
        *paths,
        gpu=gpu,
    )


def emit(k, t, b, **kw):
    c.verify(b)
    print(
        k, c.save(path(k), dict(stage=k, cost=c.cost(t), bindings=b, **kw)), flush=True
    )


def read(k, h):
    assert isinstance(h, str) and len(h) == 64
    a = c.read(path(k), h)
    assert a["stage"] == k and a["bindings"][str(A / "protocol.md")] == RULE
    c.verify(a["bindings"])
    return a
