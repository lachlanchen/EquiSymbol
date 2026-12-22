"""Immutable inputs for the reading desk. Keep rubric and weights in separate roots."""

from pathlib import Path
import os
from research.visual_dialogue import common as c


A = c.BASE / "survey-reader"
W = c.HOME / "survey-reader"
R = Path("research/survey_reader")
LIST = Path("survey-reader-files.txt")
INPUT = "0c16a68cd8c507904e6e6d020273d2cc2a5d9d17943b72edca968c95b121513d"
PLAN = "4382ac86738ddb6ff3967d8d8031e9025e2f8c1c2fe97be1e0bff5cc113db82c"
ORDER = ("sine", "water", "waves", "plant")
PAGES = {
    "plant": "1fb944ac925d461de3dbdc03e6773428f639ccb5992887c696e4c0c44f4b9925",
    "sine": "482b547ff706c2151efa8997ec7694246bd3a42511ecdce98a471a48ad4451c0",
    "water": "d714b5a5890a5a72fab93533c485224fb63f686f1395e4c6a8e982cfaa646908",
    "waves": "91d55de0836f75fd05fa2d498293ddb0b62639c2792d4e16b9b122edac0df4a6",
}
SCORE = "62169bc34fb812fee5281634c302ca48f3fe835941a2330342c68e03adace56c"
FOLDER = Path("models/glyph-stream/visual-reconsideration")


def path(stage):
    if stage not in ("fixed", "result", "adaptive", "comparison", "browser", "display"):
        raise ValueError(stage)
    return A / (stage + ".json")


def start(stage, device):
    if os.getenv("CUDA_VISIBLE_DEVICES", "") != ("0" if device else ""):
        raise ValueError("Check the device")
    if path(stage).exists():
        raise FileExistsError(stage)
    return c.start()


def pages():
    items = {
        str(A / "protocol.md"): PLAN,
        str(A / "questions.json"): INPUT,
        **{str(A / "sources" / (k + ".png")): v for k, v in PAGES.items()},
    }
    c.verify(items)
    return items | c.pins(
        [
            A / "sources/README.md",
            R / "__init__.py",
            R / "study.py",
            LIST,
            "research/visual_dialogue/common.py",
        ]
    )


def load(stage, pin):
    if not pin:
        raise ValueError("External source required")
    rec = c.read(path(stage), pin)
    if not pages().items() <= rec["bindings"].items() or rec["stage"] != stage:
        raise ValueError("Wrong source")
    c.verify(rec["bindings"])
    return rec, rec["bindings"] | {str(path(stage)): pin}


def ledger(stage, key):
    file = W / stage / "run.json"
    return c.read(file, key)


def rows():
    qs = c.read(A / "questions.json", INPUT)
    assert [q["id"] for q in qs] == list(range(1, 17))
    assert [q["source"] for q in qs] == [s for s in ORDER for _ in range(4)]
    assert [q["language"] for q in qs] == ["en", "zh"] * 8
    tasks = []
    menus = {}
    for q in qs:
        assert len(set(q["options"])) == 4
        i = ORDER.index(q["source"])
        tasks.append(
            dict(
                id=q["id"],
                source=q["source"],
                question=q["question"],
                donor=ORDER[(i + 1) % 4],
            )
        )
        menus["%02d" % q["id"]] = q["options"]
    return tasks, menus


def save(stage, t, b, **fields):
    cost = c.cost(t)
    if cost["wall_s"] >= 3600 or int(cost["memory.swap.peak"]):
        raise RuntimeError(cost)
    if not pages().items() <= b.items():
        raise ValueError("Missing source")
    c.verify(b)
    h = c.save(path(stage), dict(stage=stage, cost=cost, bindings=b, **fields))
    path(stage).chmod(0o644)
    print(stage, h, round(cost["wall_s"], 3), flush=True)
