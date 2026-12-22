"""Construct the question roster without using any evaluation answer."""

import sys
from collections import Counter
from zipfile import ZipFile

from equisymbol.visual_dialogue import binding_eyes as eye, reading, ink
from research.glyph_reentry import source as original
from research.printed_address import fetch as data
from . import study as s
from .study import c, pages

TRAIN = s.W / "questions.jsonl.gz"


def picture(row):
    pic = reading.take(row["question"]).picture()
    if "asked" in row and ink.visual_hash(pic) != row["asked"]:
        raise ValueError("Changed printed question")
    return pic


def window_stats(rows):
    counts = Counter()
    for r in rows:
        image = picture(r)
        n = eye.windows(image)[2]
        m = len(r["question"].split())
        counts["questions"] += 1
        counts["empty"] += int(n == 0)
        counts["clipped"] += int(n > eye.LIMIT)
        counts["fewer" if n < m else "more" if n > m else "equal"] += 1
        r["asked"] = ink.visual_hash(image)
        r["windows"] = n
    return dict(counts)


def assemble(opt, excluded):
    candidates, report = pages.selected("train")
    assert len(candidates) == 11129
    target_ids = {x["word"] for x in candidates}
    names = [
        r["text"] for r in c.consume(original.KEYS, opt["files"][original.KEYS.name])
    ]
    keep = {}
    for r in c.consume(original.LABELS, opt["files"][original.LABELS.name]):
        assert r["image"] not in excluded[0] and r["rgb"] not in excluded[1]
        for label in r["labels"]:
            idx = label["id"]
            if idx in target_ids:
                assert idx not in keep
                keep[idx] = (
                    r["image"],
                    r["rgb"],
                    r["source"],
                    r["size"],
                    r["member"],
                    names[label["class"]],
                    label["box"],
                    label["pixels"],
                )
    out = []
    seen = {}
    drop = Counter()
    for q in candidates:
        if q["word"] not in keep:
            drop["held_id" if q["image_id"] in excluded[0] else "absent_from_eyes"] += 1
            continue
        image, key, raw, size, member, name, box, tile = keep[q["word"]]
        assert (image, size, member, name, box) == (
            q["image_id"],
            q["size"],
            q["member"],
            q["name"],
            q["box"],
        )
        assert image not in excluded[0] and key not in excluded[1]
        index = seen.setdefault(image, len(seen))
        out.append(dict(q, raw=raw, rgb=key, slot=index, ordinal=len(out), tile=tile))
    assert len(out) >= 9000
    return out, dict(
        source=report,
        omissions=dict(drop),
        photos=len(seen),
        questions=len(out),
        unique_pixels=len({r["rgb"] for r in out}),
        names=len({r["name"] for r in out}),
        distinct_questions=len({pages.text(r["question"]) for r in out}),
    )


def roster(pin):
    r, b = s.read("source", pin)
    x = list(c.consume(TRAIN, r["private"]))
    assert len(x) == r["roster"]["questions"] and all(
        v["ordinal"] == i for i, v in enumerate(x)
    )
    return x, r, b


def main(source, method):
    t = s.begin("source")
    if source != s.SOURCE or method != s.PINS[str(s.A / "method.md")]:
        raise ValueError("Missing source or method")
    b = s.bind(s.R / "source.py")
    data.sealed(s.optics.EDITION)
    opt, old = original.read(source, [original.KEYS, original.LABELS])
    with ZipFile(pages.IMAGES) as z:
        ids, hashes = original.held(z)
    held = s.inputs()
    assert len(held) == 1584 and all(
        r["image_id"] in ids and r["rgb"] in hashes for r in held
    )
    rows, summary = assemble(opt, (ids, hashes))
    print(summary, flush=True)
    train = window_stats(rows)
    val = window_stats(held)
    words = {pages.text(r["question"]) for r in rows}
    overlap = sum(pages.text(r["question"]) in words for r in held)
    key = c.rows(TRAIN, rows)
    s.publish(
        "source",
        t,
        old | b,
        private=key,
        roster=summary,
        questions=dict(train=train, evaluation=val, repeated=overlap),
        excluded=dict(ids=len(ids), rgb=len(hashes)),
        id_overlap=0,
        pixel_overlap=0,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
