"""The same pictured page and question, with the same request to be brief."""

from pathlib import Path
import re

from research.follow_ink import study as earlier
from research.visual_quote import study as quote
from research.visual_dialogue import common as c

E = c.BASE / "asked-to-copy"
W = c.HOME / "asked-to-copy"
R = Path("research/asked_to_copy")
D = W / "emissions"
PLAN = "c904d949d6967fc7aa2913006b3ec2793ab7aae7d839c496244f7e948ab0519b"
ARMS = ("base", "write", "base_short", "write_short")
CONDITIONS = ("photo", "exchanged")
FILES = ("answers.jsonl.gz", "glyphs.zip", "attention.f32")
SHAPE = (86, 6, 9)


def start(name, *, gpu=False):
    c.check(E / "protocol.md", PLAN)
    tick = earlier.start("asked-" + name, budget=20 if gpu else 8)
    if (E / (name + ".json")).exists():
        raise FileExistsError(name)
    return tick


def read(name, pin):
    if not re.fullmatch("[0-9a-f]{64}", pin):
        raise ValueError("Need an independent SHA")
    data = c.read(E / (name + ".json"), pin)
    c.verify(data["bindings"])
    return data


def seal(name, tick, body, files):
    p = E / (name + ".json")
    c.save(
        p,
        dict(
            **body,
            cost=c.cost(tick),
            bindings=c.pins([E / "protocol.md", R / "study.py", *files]),
        ),
    )
    print(name, c.sha(p), flush=True)


def inputs(pin):
    from research.visual_quote import closure
    from research.visual_quote import read as prediction

    locked = quote.receipt("closure", pin)
    info = quote.receipt("read", locked["read"])
    fit = closure.bind(info)
    docs = prediction.roster(fit)["further"]
    src = quote.receipt("sources", fit["sources"])
    if tuple(sum(d["lang"] == lang for d in docs) for lang in quote.EXTRA) != SHAPE:
        raise ValueError("Unmatched cohort")
    controls = [
        r
        for r in closure.records(info)
        if r["panel"] == "further" and r["view"] == "photo"
    ]
    if len(controls) != len(docs) * 2:
        raise ValueError("Missing original images")
    return docs, src, controls, earlier.receipt("freeze", locked["original"])
