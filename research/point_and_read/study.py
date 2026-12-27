"""Shared release bindings for the illustrated question study."""

from pathlib import Path
import os
from research.visual_dialogue import common as c
from research.named_drawings import study as prior
from equisymbol.visual_dialogue import atlas_book as atlas, point_and_read as m, volume

__all__ = ["atlas", "m", "volume", "c", "prior"]

SEED = 20261228
A = c.BASE / "point-and-read"
W = c.HOME / "point-and-read"
R = Path("research/point_and_read")
S = Path("equisymbol/visual_dialogue")
M = Path("models/glyph-stream/point-and-read")
BANK = W / "test"
DATA = W / "strips.npz"
N = 49152
PLAN = "7af537a6177ded20c15cf302a951637ab662875337cbed81dad824d59b6485f0"
PREVIOUS = "2dd179219766bb4b34aae6af968daf7b24cdb99b1930d6b32c81baa1551859a1"


def path(name):
    return A / (name + ".json")


def begin(name, *paths, gpu=False):
    t = c.start()
    assert not path(name).exists()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    c.check(A / "protocol.md", PLAN)
    c.check("docs/forms.html", atlas.PIN)
    c.check(prior.path("reservation"), PREVIOUS)
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert W.stat().st_mode & 0o077 == 0
    return t, c.common() | c.pins(
        [
            A / "protocol.md",
            R / "study.py",
            R / "__init__.py",
            prior.path("reservation"),
            prior.R / "study.py",
            "docs/forms.html",
            *(
                S / (k + ".py")
                for k in (
                    "point_and_read",
                    "ink",
                    "atlas_book",
                    "shape_names",
                    "volume",
                    "named_drawings",
                    "visual_order",
                )
            ),
            *paths,
        ]
    )


def read(name, pin):
    assert len(pin) == 64
    d = c.read(path(name), pin)
    assert d["stage"] == name and d["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(d["bindings"])
    return d


def publish(name, t, b, **kw):
    c.verify(b)
    print(
        name,
        c.save(path(name), dict(stage=name, cost=c.cost(t), bindings=b, **kw)),
        flush=True,
    )
