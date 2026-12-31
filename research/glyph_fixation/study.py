"""Authenticate the prior material without preparing new questions."""

from pathlib import Path
import os
from research.book_history import study as h
from research.visual_dialogue import common as c

PLAN = "d3df9d47124a1525b5808ffb403bc6a718d953a063a77fac98cd23c5f8b303d2"
PRIOR = {
    "lessons": "61bee9e98f36d8829b99e27c1b679e5c5987734c1fae9972744bbd2d23024516",
    "review": "251c4c94464fe90ea4a8193b1a5c5376a0a77781e50556b80bf5eaf55460444b",
    "fit": "ab422f2c92e55ce52b63cf7a70c9301a603cb56dbebe295dbb0e77ef304bf632",
    "result": "27996185e62d114ca9287f1a223da16b1e3230d52a6088ccab219e4f915377d5",
    "recount": "51b9f980aba886530fd1d6353cf4e6afbc8aa31437970e03ea877589e4f8ea97",
    "directory": "f06419a0135c0c3e36b5de5651b837d9f1ff7b1a6e1a4fbd694cd164b495ce13",
    "emit": "a38cd3e5a0ee6f811e25a6e866280d55c1cd5fb47b9e5db34d8c0266b95d9358",
}
BASE = c.BASE / "glyph-fixation"
WORK = c.HOME / "glyph-fixation"
R = Path("research/glyph_fixation")
DEST = Path("models/glyph-stream/glyph-fixation")
ROWS = WORK / "answers.gz"
PACKETS = WORK / "packets.gz"
MEDIA = WORK / "ink.zip"
GRADES = WORK / "scores.gz"
NEW = ("fixed", "marginal")
MODELS = ("parent", "single", "pair", *NEW)
SEED = 20261227


def file(stage):
    return BASE / (stage + ".json")


def read(stage, pin):
    doc = c.read(file(stage), pin)
    assert doc["stage"] == stage and doc["bindings"][str(BASE / "protocol.md")] == PLAN
    c.verify(doc["bindings"])
    return doc


def start(stage, *paths):
    os.umask(0o077)
    t = c.start()
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    assert (
        not WORK.is_symlink()
        and WORK.stat().st_uid == os.getuid()
        and not WORK.stat().st_mode & 0o077
    )
    assert not file(stage).exists()
    assert int(c.cost(t)["memory.max"]) <= 16 << 30
    return t, c.pins(
        [
            R / "study.py",
            R / "__init__.py",
            c.check(BASE / "protocol.md", PLAN),
            "research/visual_dialogue/common.py",
            h.R / "study.py",
            h.S / "history.py",
            *paths,
        ]
    )


def end(stage, t, b, **fields):
    c.verify(b)
    cost = c.cost(t)
    n = sum(p.stat().st_size for p in WORK.rglob("*") if p.is_file())
    n += sum(p.stat().st_size for p in DEST.rglob("*") if p.is_file())
    assert n < 3 << 30 and not int(cost["memory.swap.peak"]) and cost["wall_s"] <= 6000
    key = c.save(
        file(stage), dict(stage=stage, bindings=b, cost=cost, bytes_added=n, **fields)
    )
    read(stage, key)
    print(stage, key, flush=True)
