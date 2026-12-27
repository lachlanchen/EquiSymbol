"""One release for the synthetic fit, original archive, decisions and audit."""

from pathlib import Path
from research.screen_glass import study as g
from research.united_reading.study import s, c

A = c.BASE / "reading-coordinate"
W = c.HOME / "reading-coordinate"
R = Path("research/reading_coordinate")
EYE = Path("equisymbol/reading_coordinate.py")
RULE = "d04e5694ed6bc1896afe29e96479769d6620f9126b21c98adbd49489fed574b5"
GLASS = "59128b5d1cde3b7efadb0869bf9ba7160091aa7b6ca6827cb59651bab9bddc9b"
START = "0bf8c4fbee5ab4147669a9a2d759fd63bdded23d96e0b538d9fb98beffc02c36"
CUTS = "9335c923682bca8a8f91589051bf564df06ff1c0307f3e851cec9aa0b7085374"
SEED = 512057
NEW = ("point", "count")
ARMS = ("basic", "glass", *NEW)


def path(key):
    return A / (key + ".json")


def begin(key, *paths, gpu=False):
    W.mkdir(mode=0o700, exist_ok=True, parents=True)
    assert not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    assert not path(key).exists()
    c.check(A / "protocol.md", RULE)
    return s.begin(
        "coordinate-" + key,
        A / "protocol.md",
        path("proof"),
        R / "study.py",
        R / "__init__.py",
        s.S / "eye.py",
        g.R / "study.py",
        g.receipt("fit"),
        *paths,
        gpu=gpu,
    )


def load(key, pin):
    assert len(pin) == 64
    report = c.read(path(key), pin)
    assert report["stage"] == key and report["bindings"][str(A / "protocol.md")] == RULE
    c.verify(report["bindings"])
    return report


def save(key, t, files, **fields):
    c.verify(files)
    print(
        key,
        c.save(path(key), dict(stage=key, cost=c.cost(t), bindings=files, **fields)),
        flush=True,
    )


def camera(key):
    assert key in ARMS
    if key == "basic":
        return s.EYE
    if key == "glass":
        return g.EYE
    return W / (key + ".safetensors")
