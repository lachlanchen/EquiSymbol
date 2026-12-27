"""Integrity boundaries shared by the paired absence experiment."""

import os
from pathlib import Path
from research.point_and_read import study as p
from research.visual_dialogue import common as c

ROOT = "absent-point"
A = c.BASE / ROOT
R = Path("research/absent_point")
W = c.HOME / ROOT
B = W / "pictures"
M = Path("models/glyph-stream") / ROOT
SEED = 20261230
N = 32768
ARMS = ("previous", "control", "absence")
PROTOCOL = "c705359e1834ed97d9e58316dfe75ce935e970c135e274ec78eba6e25a0b7853"
BASELINE = "cfa495153913f5349512665681752fd03c5749b7e558ff1425e368fbc54061f8"
PREVIOUS = "38537428287beeffb9c9fc285f3565f7d2931ff1ec8c6853e35933b69abbb16e"
CUTS = "b88c4ff5d9c2e05b54685a663a381b198195e06dfd316c34dfb986c38124b988"
BANK = c.BASE / "white-cuts/result.json"
DATA = W / "teaching.npz"


def path(k):
    return A / (k + ".json")


def begin(key, *files, gpu=False):
    t = c.start()
    assert not path(key).exists()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(t)["memory.max"]) <= 18 << 30
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert W.stat().st_mode & 0o077 == 0
    c.check(A / "protocol.md", PROTOCOL)
    c.check(p.path("audit"), BASELINE)
    c.check(p.path("reservation"), PREVIOUS)
    c.check(BANK, CUTS)
    c.check("docs/forms.html", p.atlas.PIN)
    return t, c.common() | c.pins(
        [
            A / "protocol.md",
            R / "study.py",
            R / "__init__.py",
            p.R / "study.py",
            p.R / "render.py",
            p.prior.R / "study.py",
            p.path("audit"),
            p.path("reservation"),
            BANK,
            "docs/forms.html",
            *(
                p.S / (k + ".py")
                for k in (
                    "point_and_read",
                    "ink",
                    "volume",
                    "shape_names",
                    "visual_order",
                    "atlas_book",
                    "named_drawings",
                )
            ),
            *files,
        ]
    )


def read(key, pin):
    d = c.read(path(key), pin)
    assert d["stage"] == key and d["bindings"][str(A / "protocol.md")] == PROTOCOL
    c.verify(d["bindings"])
    return d


def publish(key, t, b, **fields):
    c.verify(b)
    print(
        key,
        c.save(path(key), dict(stage=key, bindings=b, cost=c.cost(t), **fields)),
        flush=True,
    )
