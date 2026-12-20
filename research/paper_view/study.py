"""Four fixed image budgets and views. Load only test pixels and their addresses."""

from pathlib import Path
import re
from research.paired_fields import study as pair, sources
from research.visual_dialogue import common as c

E = c.BASE / "paper-view"
W = c.HOME / "paper-view"
D = W / "runs"
R = Path("research/paper_view")
M = Path("equisymbol/visual_dialogue")
DESIGN = {
    str(
        E / "protocol.md"
    ): "2aa6ba5da7d2045947976db504b43d266403e02842a5674d7752d1c07f6a89d6",
    str(
        E / "method.md"
    ): "0bfac8d25ff4e6af5ad592896b7c922871e5a0f1b8b772791501e6631bf8f31b",
    str(
        pair.E / "sources.json"
    ): "3b8bb161d052be2ec38b5b26551a99a9fb6cb0d1e18c2e26b17ecefba3f26a99",
    str(
        c.BASE / "live-layer" / "result.json"
    ): "90945e444a4459cc06cbcfb9393a200331259b384f9262b457f3638eea7f0c8e",
}
PAGES = 358
ARMS = {
    "full": (False, 768),
    "paper": (True, 768),
    "small": (False, 384),
    "light": (True, 384),
}
QUESTIONS = {
    "date": "What is the transaction date? Copy just the date exactly as printed.",
    "total": "What is the total amount? Copy just the amount exactly as printed, without a currency symbol.",
}
FILES = ("calls.jsonl.gz", "glyphs.zip", "views.zip", "maps.f32")
LIMIT = 64
SEED = 1200399


def start(name, gpu=False):
    c.verify(DESIGN)
    tick = pair.begin("paper-view-" + name, 20 if gpu else 8)
    if (E / (name + ".json")).exists():
        raise FileExistsError(name)
    return tick


def obtain(label, pin):
    if not re.fullmatch("[a-f0-9]{64}", pin):
        raise ValueError("External digest is mandatory")
    data = c.read(E / (label + ".json"), pin)
    c.verify(data["bindings"])
    if not DESIGN.items() <= data["bindings"].items():
        raise ValueError("Changed experiment")
    return data


def seal(label, tick, record, files):
    binds = {
        **DESIGN,
        **c.pins(
            [
                R / "study.py",
                pair.R / "study.py",
                pair.R / "sources.py",
                pair.R / "download.py",
                c.R / "common.py",
                M / "paper_view.py",
                *files,
            ]
        ),
    }
    c.verify(binds)
    p = E / (label + ".json")
    c.save(p, dict(**record, cost=c.cost(tick), bindings=binds))
    print(label, c.sha(p), flush=True)


def roster():
    obj = pair.read("sources", DESIGN[str(pair.E / "sources.json")])
    panel = [
        img
        for r in obj["panel"]
        if r["topic"] == "form" and r["lang"] == "en"
        for img in r["images"]
    ]
    if len(panel) != PAGES or any(
        len(set(r[k] for r in panel)) != PAGES
        for k in ("key", "ordinal", "rgb", "blob")
    ):
        raise ValueError("Not the enrolled physical scans")
    return panel


def originals():
    scans = list(sources.records("test"))
    if len(scans) != 361:
        raise ValueError("Incomplete test scans")
    for meta in roster():
        saved, raw = scans[meta["ordinal"]]
        if (
            set(saved) != {"key", "blob", "ordinal"}
            or not saved.items() <= meta.items()
            or c.digest(raw) != meta["blob"]
        ):
            raise ValueError("Different receipt at address")
        yield meta, raw
