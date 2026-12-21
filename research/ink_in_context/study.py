"""Addresses shared by the unnamed-mark experiment."""

from pathlib import Path
import os
import re
from research.visual_dialogue import common as c
from research.follow_ink import study as base

E = c.BASE / "ink-in-context"
W = c.HOME / "ink-in-context"
R = Path("research/ink_in_context")
M = Path("equisymbol/visual_dialogue")
MODEL = Path("models/glyph-stream/ink-in-context")
CACHE = Path(
    os.environ.get(
        "EQUISYMBOL_INK_CACHE", Path.home() / ".cache/equisymbol/ink-in-context"
    )
)
SEED = 1200408
PLAN = "e52215eb1a2642cce8d677c808430db0a615b11004863370c0edb286d500e7f4"
LOCK = "8521261cae4d761d882d521f7ea9df5ee5c4d572257a3ce923c49ed3496f12e3"
MODES = ("plain", "first", "second")
CONTEXT = ("frame", "raw")
LANGS = ("en", "zh", "es", "de")


def rank(*parts):
    return c.digest("/".join(str(i) for i in (SEED, *parts)))


def pins():
    c.check(E / "protocol.md", PLAN)
    return c.read(E / "sources.lock.json", LOCK)


def original(path):
    return c.read(c.BASE / (path + ".json"), pins()[path])


def admission(name, budget=8):
    tick = base.start("unknown-" + name, budget=budget)
    pins()
    if (E / (name + ".json")).exists():
        raise FileExistsError(name)
    return tick


def receive(name, external):
    if not re.fullmatch(r"[0-9a-f]{64}", external):
        raise ValueError("Missing external receipt")
    r = c.read(E / (name + ".json"), external)
    c.verify(r["bindings"])
    return r


def publish(name, fields, tick, *files):
    b = c.pins([E / "protocol.md", E / "sources.lock.json", R / "study.py", *files])
    record = dict(**fields, cost=c.cost(tick), bindings=b)
    digest = c.save(E / (name + ".json"), record)
    print(name, digest, round(record["cost"]["wall_s"], 2), flush=True)
