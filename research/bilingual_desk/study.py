"""Keep all review articles, answers, rendered marks and boxes local."""

import os
import sys
from pathlib import Path

from research.reading_reflow import study as old
from research.visual_dialogue import common as c


NAME = "bilingual-desk"
PLAN = "b9d50598ebfaf5b4df2934ed45f75f41e4395613681a3acf85809ec18b745747"
PICTURES = "aaedcb9a50673c03ca94d7b74796ca5eeaabc900b6ec728eee3809383168baa3"
RESERVE = "e5f675f32b29bd0f890992c9fb3433c1c4b388ddc913c74556a42686680af72b"
PREVIOUS = "7cfd5b2615ea08da6c8a8011416330360fafe51b82f4458a1f37c7f8ab7c9fbe"
MODEL = "bf4901ab00b27364f54a112c7244a4b567609bb2f93b35ce73bb01b3f3366a6b"
LANG = {"en": 128, "zh": 124}
VIEWS = ("typed", "pictured", "moved")
SEED = 30270177
A = c.BASE / NAME
W = c.HOME / NAME
R = Path("research/bilingual_desk")
E = Path("equisymbol")
SOURCES = "calls.gz"
ASKS = "questions.zip"
APPS = "replies.gz"
PIXELS = "glyphs.zip"
VOTES = "votes.gz"


def path(k):
    return A / (k + ".json")


def start(k, *deps):
    t = c.start()
    assert (
        __debug__
        and sys.flags.optimize == 0
        and os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("-1", "")
    )
    assert int(c.cost(t)["memory.max"]) <= 9 << 30 and not path(k).exists()
    assert c.sha(A / "protocol.md") == PLAN and c.sha(path("reader")) == MODEL
    os.umask(0o077)
    W.mkdir(parents=True, exist_ok=True, mode=0o700)
    assert W.is_dir() and not W.is_symlink() and W.stat().st_mode & 0o077 == 0
    return t, c.pins(
        [
            R / "study.py",
            R / "__init__.py",
            R / "manifest.py",
            A / "protocol.md",
            path("reader"),
            "research/visual_dialogue/common.py",
            old.R / "study.py",
            E / "bilingual_reader.py",
            E / "mark_sheet.py",
            *deps,
        ]
    )


def read(k, pin):
    doc = c.read(path(k), pin)
    assert doc["stage"] == k and doc["bindings"][str(A / "protocol.md")] == PLAN
    c.verify(doc["bindings"])
    return doc


def finish(k, t, b, **kw):
    c.verify(b)
    cost = c.cost(t)
    assert cost["memory.swap.peak"] == "0"
    size = sum(f.stat().st_size for f in W.iterdir() if f.is_file())
    assert size < 2 << 30
    pin = c.save(path(k), dict(stage=k, cost=cost, storage=size, bindings=b, **kw))
    read(k, pin)
    print(k, pin, flush=True)


def file(doc, key):
    return c.check(W / key, doc["files"][key])


def rows(doc, key):
    return c.consume(W / key, doc["files"][key])


def sources():
    from research.reading_reflow import pictures

    doc = old.read("pictures", PICTURES)
    assert doc["reserve"] == RESERVE
    data = [v for v in old.rows(doc, pictures.INDEX) if v["panel"] == "further"]
    assert len(data) == 504 and len({v["id"] for v in data}) == 504
    for lang, num in LANG.items():
        section = [x for x in data if x["language"] == lang]
        assert len(section) == num * 2
        assert all(
            len({str(x[k]) for x in section}) == num
            for k in ("group", "document", "passage")
        )
        assert len({x["images"]["clean"] for x in section}) == num
    return doc, data


def page_bank(doc):
    from research.reading_reflow import pictures

    return old.file(doc, pictures.BOOK)
