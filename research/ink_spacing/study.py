"""Reversible spacing on supplied glyph streams. No held translations here."""

import os
from pathlib import Path

from research.visual_dialogue import common as c

R = Path("research/ink_spacing")
A = c.BASE / "ink-spacing"
W = c.HOME / "ink-spacing"
PANEL = "27ece977721b7e78f163ac923c476e43742deae3d1e9226645bd8750ca60ed45"
BIND = {
    "protocol.md": "0986372aebb29db863356895aaa56c1383499c1c5e076ac4de65e8a59248989e",
    "comparison.md": "85fb37722d7a2c5652fcb0e79097ec208177f10434e684113fd00e75ae098dc1",
    "theory.md": "fcbd2116c5e4606ef146c9cf888a0f3d98d8bed16f00ea0ddaaf5605d0732043",
    "proof.json": "c688f5e7a512d9da5e90c7880fede753356aa57fa0999fde53f0a3d30ed53284",
    "recovery.json": "0b53edd13eb8b43238ef194968924c666e08e9ba89fce46ad1ce014eb78a658c",
}
VIEWS = ("default", "grid", "close", "exchange", "typeset")
DIRECTIONS = ("en-zh", "zh-en")
TOTAL = 429 * len(VIEWS)


def path(name):
    return A / (name + ".json")


def bind(*more):
    return c.common() | c.pins(
        [
            *(A / name for name in BIND),
            c.E / "panel.json",
            "research/formal/InkSpacing.lean",
            "equisymbol/visible_reply.py",
            "radial/stream_exchange.py",
            c.M / "ink_spacing.py",
            c.M / "reading.py",
            R / "__init__.py",
            R / "study.py",
            *more,
        ]
    )


def begin(name, gpu=False):
    t = c.start()
    assert os.getenv("CUDA_VISIBLE_DEVICES", "") in (("0",) if gpu else ("", "-1"))
    assert int(c.cost(t)["memory.max"]) <= (20 if gpu else 12) << 30
    if path(name).exists():
        raise FileExistsError(path(name))
    W.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        not W.is_symlink()
        and W.stat().st_uid == os.getuid()
        and not W.stat().st_mode & 0o077
    )
    c.verify({A / key: h for key, h in BIND.items()})
    c.check(c.E / "panel.json", PANEL)
    proof = c.read(A / "proof.json")
    assert proof["count"] == 10
    for key, record in proof["modules"].items():
        c.check(key, record["source"])
    old = c.read(A / "recovery.json")
    c.verify(old["bindings"])
    assert old["roundtrips"] == 57 and old["marks"] == 901
    return t


def read(name, pin):
    if not pin:
        raise ValueError("External receipt digest required")
    out = c.read(path(name), pin)
    assert out["stage"] == name and all(
        out["bindings"][str(A / key)] == value for key, value in BIND.items()
    )
    c.verify(out["bindings"])
    return out


def publish(name, t, bound, **values):
    c.verify(bound)
    h = c.save(path(name), dict(stage=name, cost=c.cost(t), bindings=bound, **values))
    print(name, h, round(c.cost(t)["wall_s"], 2), flush=True)
