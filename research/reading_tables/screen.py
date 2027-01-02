"""Exclude whole contact matches by digest before creating the training questions."""

from collections import Counter
import html
import re
import sys
import json
from . import study as s
from .study import c
from .selection import letters
from .source import TRAIN, target
from .archives import DIR

FIELDS = ("address", "local", "office", "name")


def protected(pages):
    masks = set()
    for page in pages:
        for entry in page["rows"]:
            for key in FIELDS:
                value = entry[key]["text"]
                forms = [value]
                if key in ("local", "office"):
                    forms.extend(re.findall(r"(?:\d[\s-]*){8}", value))
                masks.update(c.digest(letters(x)) for x in forms if letters(x))
    return masks


def clean(value):
    return " ".join(html.unescape(re.sub(r"<[^<>]*>", " ", value)).split())


def records(row, kind, i):
    result = {}
    for lang, code in (("en", "en"), ("tc", "cn")):
        result[lang] = {
            key: clean(row[column + "_" + code])
            for key, column in (
                ("name", "Name"),
                ("address", "Address"),
                ("district", "District"),
            )
        }
        result[lang]["phone"] = clean(row["Phone"])
        result[lang]["site"] = clean(row["GIHS"])
    return dict(collection=kind, index=i, fields=result)


def related(item, masked):
    names = set()
    for section in item["fields"].values():
        for k in ("name", "address", "phone"):
            names.add(section[k])
        names.update(re.findall(r"(?:\d[\s-]*){8}", section["phone"]))
    return any(c.digest(letters(x)) in masked for x in names if letters(x))


def main(pin):
    t, b, panel = s.begin(
        "screen",
        [
            s.R / "screen.py",
            s.R / "selection.py",
            s.R / "source.py",
            s.R / "archives.py",
            s.path("capture"),
            s.path("source"),
            s.path("archives"),
            s.path("selection"),
            s.path("screens"),
        ],
        "panel",
        pin,
    )
    sources = s.read("source", panel["source"])
    archive = s.read("archives", b[str(s.path("archives"))])
    selections = s.read("selection", b[str(s.path("selection"))])
    assert selections["archives"] == b[str(s.path("archives"))]
    capture = s.read("capture", panel["capture"])
    avoid = set()
    questions = set()
    masks = {}
    for part in s.PARTS:
        name = part + ".json"
        masks[part] = protected(c.read(s.W / name, capture["files"][name]))
        avoid.update(masks[part])
        questions.update(
            c.digest(letters(q["request"]))
            for q in s.lines(part + "-jobs.jsonl.gz", panel)
        )
    cases = s.lines("wiki-dev.jsonl.gz", selections)
    questions.update(c.digest(letters(q["prompt"])) for q in cases)
    stats = {}
    items = []
    for kind, path, p in (
        ("sc", target(TRAIN), sources["train"]["body"]),
        *(
            (k, DIR / (k + ".json"), archive["urls"][k + ".json"]["sha256"])
            for k in ("sg", "tc")
        ),
    ):
        doc = json.loads(c.check(path, p).read_bytes())
        counts = Counter()
        for i, row in enumerate(doc):
            rec = records(row, kind, i)
            counts["all"] += 1
            if related(rec, avoid):
                counts["excluded"] += 1
                for split, mask in masks.items():
                    if related(rec, mask):
                        counts["matches_" + split] += 1
                continue
            if not all(
                all(letters(x) for x in v.values()) for v in rec["fields"].values()
            ):
                counts["missing"] += 1
                continue
            assert not related(rec, masks["reserve"])
            counts["retained"] += 1
            items.append(rec)
        stats[kind] = counts
    wiki = s.lines("wiki-training.jsonl.gz", selections)
    allowed = [
        q
        for q in wiki
        if all(
            c.digest(letters(cell)) not in avoid for row in q["grid"] for cell in row
        )
        and c.digest(letters(q["prompt"])) not in questions
    ]
    print(stats, len(allowed), flush=True)
    files = {
        "contacts.jsonl.gz": c.rows(s.W / "contacts.jsonl.gz", items),
        "distinct-wiki.jsonl.gz": c.rows(s.W / "distinct-wiki.jsonl.gz", allowed),
        "question-fingerprints.json": c.save(
            s.W / "question-fingerprints.json", sorted(questions)
        ),
    }
    s.finish(
        "screen",
        t,
        b,
        files,
        panel=pin,
        unique_fields=len(avoid),
        unique_prompts=len(questions),
        collections=stats,
        contacts=len(items),
        original=len(wiki),
        distinct=len(allowed),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
