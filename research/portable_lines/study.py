"""Private execution and public aggregate evidence for the local delivery."""

from pathlib import Path
from research.visual_dialogue import common as c

PLAN = "9e6113ed704087cae047120079f8188ad6104996531f20be3395c0405c7f2f09"
SCREEN = "6035fd991ad8bb0b3a957c7cd2f45734371b8614b29f74d0c5bde1f76906ba45"
OLD = "73e6a258eac5789f38d7cddd09841c3c800aab3b02f143ee2e1fc96ae94988d3"
D = Path("equisymbol/portable_lines")
R = Path("research/portable_lines")
A = c.BASE / "portable-lines"
W = c.HOME / "portable-lines"
HTML = W / "Lines.html"
PREV = c.BASE / "screen-energy"
MEDIA = c.HOME / "screen-energy"


def open_stage():
    t = c.start()
    c.check(A / "protocol.md", PLAN)
    assert int(c.cost(t)["memory.max"]) <= 5 << 30
    return t


def sources():
    return c.pins(
        [
            A / "protocol.md",
            D.parent / "phrase_runs.cpp",
            *sorted(
                x
                for x in D.iterdir()
                if x.is_file() and x.suffix in {".py", ".js", ".css", ".html", ".cpp"}
            ),
            *sorted(R.glob("*.py")),
            *sorted(R.glob("*.cjs")),
        ]
    )


def release(stage, t, b, **kwargs):
    c.verify(b)
    usage = c.cost(t)
    assert int(usage["memory.swap.peak"]) == 0
    doc = dict(stage=stage, bindings=b, cost=usage, **kwargs)
    pin = c.save(A / (stage + ".json"), doc)
    assert c.read(A / (stage + ".json"), pin) == doc
    print(stage, pin, flush=True)
    return pin


def verified(stage, pin):
    x = c.read(A / (stage + ".json"), pin)
    assert x["stage"] == stage and x["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(x["bindings"])
    return x


def screens():
    view = c.read(PREV / "render.json", SCREEN)
    ledger = list(
        c.consume(MEDIA / "screens.jsonl.gz", view["files"]["screens.jsonl.gz"])
    )
    cases = {(r["index"], r["view"]): r for r in ledger}
    assert len(cases) == len(ledger) == 384
    c.check(MEDIA / "screens.zip", view["files"]["screens.zip"])
    assert all(
        len(x["images"]) == 3 and all(i["sha"] for i in x["images"]) for x in ledger
    )
    return [
        dict(
            id=cases[i, layout]["id"],
            position=i,
            slot=k,
            view=layout,
            page=cases[i, layout]["images"][0]["sha"],
            question=cases[i, layout]["images"][k + 1]["sha"],
        )
        for i in range(192)
        for k in range(2)
        for layout in ("page", "phone")
    ]
