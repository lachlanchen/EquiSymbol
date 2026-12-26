"""Project original CMMLU pages. Answers are isolated at CSV admission."""

from collections import Counter
import csv
from functools import lru_cache
from io import TextIOWrapper
import sys
from pathlib import Path
import unicodedata
from zipfile import ZipFile
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont
import pyarrow.parquet as pq
from research.twin_print import pairs, draw, study as twin
from research.visual_dialogue import common as c
from research.visual_prefill import sources
from . import study as s, fit


FONT = Path("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc")
SERIF = "93069d8e9e45d515cc421c971a79e6a5777704b348e36a9ef86578bf58adef77"


def clean(x):
    return "".join(c.normalize(x).split())


def old(pin):
    prior, early = pairs.blocks()
    prior.update(r["question"] for r in early.values())
    t = twin.read("pairs", pin)
    for p in (pairs.FITTING, pairs.RESERVED):
        for case in c.consume(p, t["files"][p.name]):
            prior.add(case["passage"])
            prior.update(q["question"] for q in case["examples"])
    sources.restore(s.CEVAL)
    for k in sources.SUBJECTS:
        q = pq.ParquetFile(sources.D / (k + ".parquet")).read(
            columns=["question"], use_threads=False
        )
        prior.update(q.column(0).to_pylist())
    return {clean(q) for q in prior if clean(q)}


@lru_cache(None)
def face():
    with TTFont(c.check(FONT, SERIF), fontNumber=2) as book:
        marks = frozenset(book.getBestCmap())
    return ImageFont.truetype(str(FONT), 28, index=2), marks


@lru_cache(18000)
def square(ch):
    if ch.isspace():
        return Image.new("L", (32, 32), 255)
    font, marks = face()
    if ord(ch) not in marks or unicodedata.category(ch).startswith("C"):
        raise ValueError("unsupported")
    tile = Image.new("L", (64, 64), 0)
    ImageDraw.Draw(tile).text((32, 42), ch, fill=255, font=font, anchor="ms")
    b = tile.getbbox()
    if b is None or b[2] - b[0] > 32 or b[3] - b[1] > 32:
        raise ValueError("glyph size")
    x = min(b[0], max(16, b[2] - 32))
    y = min(b[1], max(16, b[3] - 32))
    return tile.crop((x, y, x + 32, y + 32)).point([255 - i for i in range(256)])


def content(source, reverse):
    options = source["options"]
    return "\n".join(
        [
            source["stem"],
            *[
                f"{k}. {v}"
                for k, v in zip(
                    "ABCD", options[::-1] if reverse else options, strict=True
                )
            ],
            "请只回答选项的字母。",
        ]
    )


def image(text, style):
    if style == "jpeg":
        return fit.degrade(image(text, "square"), 0.875)
    if style not in ("proportional", "square"):
        raise ValueError("layout")
    w = 28 * 32
    placed = []
    y = -32
    for line in text.split("\n"):
        x = 0
        y += 32
        for ch in line:
            t = square(ch) if style == "square" else draw.tile(ch, "proportional")
            if x + t.width > w:
                x, y = 0, y + 32
            placed.append((t, (x, y)))
            x += t.width
    h = y + 32
    if w * h > 1536 * 1024:
        raise ValueError("large")
    picture = Image.new("L", (w, h), 255)
    for tile, pos in placed:
        picture.paste(tile, pos)
    return picture.convert("RGB")


def sources_only():
    questions = []
    labels = []
    with ZipFile(c.check(s.ORIGINAL, s.SHA)) as book:
        for sub in s.SUBJECTS:
            with book.open("test/" + sub + ".csv") as fd:
                stream = csv.reader(TextIOWrapper(fd, encoding="utf-8-sig", newline=""))
                assert next(stream) == ["", "Question", *"ABCD", "Answer"]
                for i, row in enumerate(stream):
                    source, question, *opts, answer = row
                    key = c.digest(f"rhythm/{s.SEED}/{sub}/{i}")
                    good = answer in list("ABCD")
                    labels.append(dict(id=key, subject=sub, index=i, answer=answer))
                    questions.append(
                        dict(
                            subject=sub,
                            index=i,
                            id=key,
                            stem=question,
                            options=opts,
                            valid=good,
                        )
                    )
    return questions, labels


def reasons(q, prior, repeated, overlap):
    k = clean(q["stem"])
    options = [clean(z) for z in q["options"]]
    if not q["valid"] or not k or len(options) != 4 or not all(options):
        return "malformed"
    if len(set(options)) != 4 or repeated[k] > 1:
        return "duplicate"
    if k in prior:
        return "prior"
    if any(v in overlap for v in pairs.wordsplit(k, 32)):
        return "overlap"
    for flip in (False, True):
        text = content(q, flip)
        if "<|" in text or any(ch in text for ch in ("\r", "\x00")):
            return "control"
        for mode in ("square", "proportional"):
            try:
                image(text, mode)
            except ValueError as e:
                return str(e)
    return "admissible"


def main(pin):
    t = s.begin("selection")
    state = s.read("fit", pin)
    bound = state["bindings"] | s.bind(
        s.R / "select.py",
        sources.C / "sources.py",
        sources.E / "publishers.json",
        FONT,
        s.path("fit"),
        s.MODEL,
    )
    prior = old(state["pairs"])
    prompts, keys = sources_only()
    tags = c.rows(s.KEYS, keys)
    del keys
    repeated = Counter(clean(x["stem"]) for x in prompts)
    watch = {v for stem in repeated for v in pairs.wordsplit(stem, 32)}
    overlap = watch.intersection(v for stem in prior for v in pairs.wordsplit(stem, 32))
    report = {}
    plans = []
    archive = []
    for sub in s.SUBJECTS:
        rows = sorted(
            (r for r in prompts if r["subject"] == sub), key=lambda r: r["id"]
        )
        eligible = []
        filters = Counter()
        for r in rows:
            why = reasons(r, prior, repeated, overlap)
            filters[why] += 1
            archive.append(dict(id=r["id"], subject=sub, index=r["index"], status=why))
            if why == "admissible":
                eligible.append(r)
        for j, q in enumerate(eligible[:32]):
            plans.append({**q, "ordinal": j})
        report[sub] = dict(
            eligible=len(eligible),
            selected=min(len(eligible), 32),
            all=len(rows),
            filters=filters,
        )
        print(sub, filters, flush=True)
    assert len({clean(q["stem"]) for q in plans}) == len(plans)
    roster = c.rows(s.PLANS, plans)
    log = c.rows(s.W / "eligibility.jsonl.gz", archive)
    s.publish(
        "selection",
        t,
        bound,
        fit=pin,
        source=s.SHA,
        prior_questions=len(prior),
        conditions=report,
        available=all(m["selected"] >= 24 for m in report.values()),
        n=len(plans),
        plans=roster,
        exclusions=log,
        keys=tags,
        archive_subjects=len(s.SUBJECTS),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
