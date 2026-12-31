"""Visible glyphs and exact arithmetic on one report page."""

import os
from pathlib import Path
from research.visual_dialogue import common as c

BASE = c.BASE / "visible-page"
WORK = c.HOME / "visible-page"
ROOT = Path("research/visible_page")
RELEASE = c.HOME / "tat-dqa"
REVISION = "bc46208b22f0bfe47152c98fd0938d238ce868c2"
TRAIN = RELEASE / "tatdqa_dataset_train.json"
DEV = RELEASE / "tatdqa_dataset_dev.json"
PAGES = RELEASE / "tatdqa_docs_dev.zip"
RULE = "4c019c5715a47ee6b33a7f7ebc0e7bc53ff7f381a8ebfc98f5923b21200a562f"
FOLLOW = "be62d8700b356cdb7b173f878a262f06b70d86127557a42bbed790ce6551a7dc"
ART = {
    TRAIN: "3025b4ca9c3c87f5ecd2c504371e1ee92929ef1f31d8a3ac38bc3a5376582fab",
    DEV: "07395642f317754ed22bd8330525af7c1e15b7189efdf046cd0a257fc3178fcb",
    PAGES: "0e463045f3f89dcfd0e7238480fc931bd5f301883d9a022d4bd54d3f9c3ee080",
}
PDF = Path("equisymbol/visible_pdf.py")
CALC = Path("equisymbol/visible_math.py")
MODEL = Path("equisymbol/page_arithmetic.py")
SOURCES = WORK / "prompts.jsonl.gz"
NATIVE = WORK / "replies.jsonl.gz"
LEDGER = WORK / "observed.zip"
MICRO = WORK / "measurements.jsonl.gz"
ARM = ("number", "expression", "both", "exchanged", "glyphs")
SEED = 20270104
REPS = 10000


def file(stage):
    return BASE / (stage + ".json")


def read(stage, pin):
    doc = c.read(file(stage), pin)
    c.verify(doc["bindings"])
    assert doc["stage"] == stage and doc["bindings"][str(BASE / "protocol.md")] == RULE
    assert doc["bindings"][str(BASE / "overlap.md")] == FOLLOW
    return doc


def begin(stage, *more):
    os.umask(0o077)
    t = c.start()
    assert not file(stage).exists()
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        WORK.stat().st_uid == os.getuid()
        and not WORK.is_symlink()
        and not WORK.stat().st_mode & 0o077
    )
    return t, c.pins(
        [
            c.check(BASE / "protocol.md", RULE),
            c.check(BASE / "overlap.md", FOLLOW),
            ROOT / "__init__.py",
            ROOT / "study.py",
            "research/visual_dialogue/common.py",
            *more,
        ]
    )


def end(stage, t, b, **extras):
    c.verify(b)
    data = c.cost(t)
    private = sum(p.stat().st_size for p in WORK.rglob("*") if p.is_file())
    assert private < 3 << 30
    assert int(data["memory.swap.peak"]) == 0 and data["wall_s"] <= 7200
    pin = c.save(
        file(stage),
        dict(stage=stage, cost=data, accounted_bytes=private, bindings=b, **extras),
    )
    read(stage, pin)
    print(stage, pin, flush=True)
