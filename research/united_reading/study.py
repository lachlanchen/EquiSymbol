"""The two public courses and their specialists are immutable."""

from pathlib import Path
from research.branch_reading import study as b
from research.branch_reading.study import old as w, s, c


R = Path("research/united_reading")
A = c.BASE / "united-reading"
W = c.HOME / "united-reading"
RULE = "3022905e2762130b14746c59d0d0b5181ec4b7ae7f11df061e0955ecaeccfaf0"
INIT = "0615812281624f1b811c97d9bc7f79469923fcd9118696522fa3d2e1712407a0"
SPAN = "17061925508b29392629b6618f73d600d5e7ca9bec30cb4bb531331b0a3c6340"
OPTION = "bbac981c15c3ea14659e351ff743420b109f2070d8e67938de7169fe45a79636"
FULL = "69bb220a3ed9f2746e11501b805a962afc0e8e0acd69f10cb1edf63838bbd9bf"
ORIGINALS = (
    "1c88043ffe63b160f24cae3898cec6bd3c1efe03b331a374c48cf206bcf88322",
    "1137d86f1d05be49bb8dd75644df7b7bdd7d830a4591e409ba8536556dc5dd77",
)
SEED = 512054
FITS = ("mix", "transfer")
ARMS = ("sequential", *FITS)


def path(k):
    return A / (k + ".json")


def begin(k, *parts, gpu=False):
    assert not path(k).exists()
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    if W.is_symlink() or W.stat().st_mode & 0o077:
        raise PermissionError(W)
    c.check(A / "protocol.md", RULE)
    return s.begin(
        "united-" + k,
        A / "protocol.md",
        R / "__init__.py",
        R / "study.py",
        w.R / "study.py",
        b.R / "study.py",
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


def teachers():
    a = b.prior()
    f = b.read("full", FULL)
    assert f["initial"] == a["final"] and a["course"] == SPAN and f["course"] == OPTION
    assert a["total"] == f["total"] == 85836590
    c.check(w.W / "whole.safetensors", a["state"])
    c.check(b.W / "full.safetensors", f["state"])
    return a, f
