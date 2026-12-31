"""Binding and resource accounting for printed subject selection."""

from pathlib import Path
import os
from research.book_history import study as h
from research.visual_dialogue import common as c
from research.glyph_fixation.study import PRIOR


BASE = c.BASE / "subject-gate"
WORK = c.HOME / "subject-gate"
DEST = Path("models/glyph-stream/subject-gate")
NET = h.S / "subject_gate.py"
R = Path("research/subject_gate")
PLAN = "a3829d3a77813a15ba41fb7d9dc07966de54a6907d1c0fba8eb37cfa7b5827d1"
SEED = 30270185
INQUIRY = c.BASE / "history-inquiry/reservation.json"
QPIN = "812ba176333124f209128242f056ee22cfc8594144f110e81459a0ba742946c9"
OLD = dict(PRIOR)
N = 24
ARMS = ("single", "pair", "count", "visual")
PANELS = ("new", "retained")


def path(stage):
    return BASE / (stage + ".json")


def read(stage, pin):
    r = c.read(path(stage), pin)
    assert r["stage"] == stage and r["bindings"][str(BASE / "protocol.md")] == PLAN
    c.verify(r["bindings"])
    return r


def start(stage, *files):
    os.umask(0o077)
    t = c.start()
    if path(stage).exists():
        raise FileExistsError(path(stage))
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        not WORK.is_symlink()
        and WORK.stat().st_uid == os.getuid()
        and not WORK.stat().st_mode & 0o077
    )
    assert int(c.cost(t)["memory.max"]) <= 16 << 30
    pins = c.pins(
        (
            R / "__init__.py",
            R / "study.py",
            R / "questions.py",
            c.check(BASE / "protocol.md", PLAN),
            "research/visual_dialogue/common.py",
            "research/glyph_fixation/study.py",
            h.R / "study.py",
            *files,
        )
    )
    return t, pins


def end(stage, t, b, **kw):
    c.verify(b)
    size = sum(
        f.stat().st_size
        for base in [WORK, DEST]
        for f in base.rglob("*")
        if f.is_file()
    )
    cost = c.cost(t)
    assert size < 2 << 30 and not int(cost["memory.swap.peak"])
    limit = 1200 if stage == "fit" else (4500 if stage == "emit" else 2700)
    assert cost["wall_s"] <= limit
    pin = c.save(
        path(stage), dict(stage=stage, bindings=b, cost=cost, bytes_added=size, **kw)
    )
    read(stage, pin)
    print(stage, pin, flush=True)
