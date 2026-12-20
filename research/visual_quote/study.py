"""Immutable study and artifact addresses."""

from pathlib import Path
import re

from research.visual_dialogue import common as c
from research.follow_ink import study as previous

SEED = 1200397
E = c.BASE / "visual-quote"
W = c.HOME / "visual-quote"
R = Path("research/visual_quote")
M = previous.M
PLAN = "f04275e6867eb96d817a38ac59aeeda314b78651d9a1b76cc67ae36bb665829a"
ARMS = ("place", "predict", "both")
VIEWS = ("photo", "typed")
EXTRA = ("en", "es", "de")
PANELS = (("earlier", previous.LANGS), ("further", EXTRA))
n_steps = 8 * 434


def start(name, budget=8):
    c.check(E / "protocol.md", PLAN)
    tick = previous.start("quote-" + name, budget=budget)
    if (E / (name + ".json")).exists():
        raise FileExistsError(name)
    return tick


def receipt(name, pin):
    if not re.fullmatch("[a-f0-9]{64}", pin):
        raise ValueError("Missing external seal")
    data = c.read(E / (name + ".json"), pin)
    c.verify(data["bindings"])
    return data


def publish(name, body, tick, files):
    src = [E / "protocol.md", R / "study.py", *files]
    out = E / (name + ".json")
    out.parent.mkdir(exist_ok=True, parents=True)
    data = dict(**body, cost=c.cost(tick), bindings=c.pins(src))
    c.save(out, data)
    print("sealed", name, c.sha(out), round(data["cost"]["wall_s"], 2), flush=True)
