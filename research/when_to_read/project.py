"""Rebuild each test photograph before the controller is used."""

from collections import Counter
from hashlib import sha256
from zipfile import ZipFile, ZipInfo
import sys

from radial.stream_folio import png
from equisymbol.visual_dialogue import ink
from research.reading_intention import choose as earlier
from research.glyph_citations import study as quotes
from research.visual_dialogue import common as c
from . import study as s

PANEL = "b37f095775425d1ff2a67c7a2865d1d9917b19ba49a8086bdcf7e2a648f9a8c5"
GENERAL = earlier.GENERAL
LANG = ("en", "zh")
NEGATIVE = (
    (
        "Use {0} in a sentence a child could understand.",
        "请用「{0}」造一个小学生能读懂的句子。",
    ),
    (
        "Write a tiny story about a traveller. Include {0} in your story.",
        "写个关于旅人的小故事，用上「{0}」。",
    ),
    ("Make up a question containing {0}.", "请用「{0}」写一个问句。"),
    ("Write a line of dialogue that includes {0}.", "写一句对话，里面要有「{0}」。"),
)


def examples(data):
    for r in c.consume(quotes.W / "sources.jsonl.gz", data["sources"]):
        for language, q, template in zip(
            LANG, r["questions"], NEGATIVE[r["index"] % 4], strict=True
        ):
            photo = ink.snapshot(q["text"])
            assert ink.visual_hash(photo) == q["photo"]
            yield r["pool"], r["rank"], language, True, photo
            extra = template.format(r["title"])
            assert ink.supported(extra)
            yield r["pool"], r["rank"], language, False, ink.snapshot(extra)
    for r in earlier.panel(PANEL):
        for q in r["questions"]:
            if not q["task"]:
                continue
            photo = ink.snapshot(q["text"], serif=q["serif"], damage=q["damage"])
            assert ink.visual_hash(photo) == q["question"]
            yield "order", r["rank"], q["lang"], True, photo
    general, location = earlier.extra.restore(GENERAL)
    with ZipFile(location) as f:
        for q in general:
            if q["views"]["picture"] is None:
                continue
            data = f.read(q["png"] + ".png")
            assert c.digest(data) == q["png"]
            image = ink.snapshot(data)
            assert ink.visual_hash(image) == q["visual"]
            yield q["task"], str(q["i"]), q["task"], False, image


def main(pin):
    t = s.begin("data")
    data = quotes.read("data", pin)
    b = data["bindings"] | s.bind(
        s.MODULE,
        s.R / "project.py",
        quotes.path("data"),
        earlier.SOURCE,
        earlier.R / "choose.py",
        earlier.extra.C / "selection.py",
        earlier.extra.E / "sources.json",
        c.M / "ink.py",
    )
    photos = []
    seen = set()
    with ZipFile(s.IMAGES, "x") as f:
        for task, entry, lang, label, photo in examples(data):
            raw = png(photo)
            key = sha256(raw).hexdigest()
            if key not in seen:
                f.writestr(ZipInfo(key + ".png"), raw)
                seen.add(key)
            i = len(photos)
            rank = c.digest(f"decision/1200796/{i}/{key}")
            photos.append(
                (
                    rank,
                    dict(id=rank, photo=key, rgb=ink.visual_hash(photo)),
                    dict(
                        id=rank,
                        collection=task,
                        family=entry,
                        language=lang,
                        book=label,
                    ),
                )
            )
    photos.sort(key=lambda x: x[0])
    assert len(photos) == len({r[0] for r in photos})
    counts = Counter(x["collection"] for _, _, x in photos)
    assert counts["order"] == 512
    assert counts["sign"] + counts["word"] == 2 * data["requests"]
    assert all(counts[k] >= 64 for k in ("word", "sign"))
    absent = {k: n - counts[k] for k, n in earlier.extra.COUNTS.items()}
    assert all(0 <= n < earlier.extra.COUNTS[k] for k, n in absent.items())
    s.publish(
        "data",
        t,
        b,
        citations=pin,
        sources=c.rows(s.SOURCES, [r[1] for r in photos]),
        targets=c.rows(s.TARGETS, [r[2] for r in photos]),
        pictures=c.sha(s.IMAGES),
        total=len(photos),
        distinct=len(seen),
        counts=counts,
        absent=absent,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
