"""Register intact report pages and questions. Keep development labels outside model access."""

from collections import Counter
from functools import lru_cache
import json
import sys
from zipfile import ZipFile
from PIL import ImageFont, ImageDraw, Image
from fontTools.ttLib import TTFont
from radial.stream_folio import png
from . import study as s
from .study import c

WIDTH = 1310
PAD = 17
BUDGET = 2350000


def entries(split):
    if split not in ("train", "dev"):
        raise ValueError("Unknown split")
    with ZipFile(c.check(s.RELEASE, s.SOURCE)) as z:
        raw = z.read("data/" + split + ".json")
    if split == "train":
        assert c.digest(raw) == s.TRAIN
    return json.loads(raw), c.digest(raw)


def fold(words):
    return c.digest(" ".join(" ".join(words).casefold().split()))


def address(row):
    parts = row["filename"].split("/")
    assert len(parts) == 3 and parts[0] and parts[1]
    q = row["annotation"]["dialogue_break"]
    doc = [
        *row["pre_text"],
        *(t for line in row["table"] for t in line),
        *row["post_text"],
    ]
    return dict(
        family="/".join(parts[:2]).casefold(),
        key=row["id"],
        questions=q,
        rank=c.digest("rolling-report/1/" + row["id"]),
        content=fold(doc),
        dialogue=fold(q),
    )


def clean(q):
    return 2 <= len(q) <= 9 and all(
        isinstance(x, str) and x.strip() and len(x) <= 8192 for x in q
    )


def train_parts():
    raw, sha = entries("train")
    assert sha == s.TRAIN and len(raw) == 3037
    all_ = set()
    calls = []
    held = []
    for r in sorted(raw, key=lambda r: address(r)["rank"]):
        a = address(r)
        tags = set((k, a[k]) for k in ("content", "dialogue"))
        if tags & all_:
            continue
        all_.update(tags)
        a["reference"] = r["annotation"]["exe_ans_list"]
        assert len(a["questions"]) == len(a["reference"])
        # Training can include single-turn examples for the call action.
        assert all(isinstance(x, str) and x.strip() for x in a["questions"])
        dest = (
            held
            if int(c.digest("amount-calibration/1/" + a["family"]), 16) % 5 == 0
            else calls
        )
        dest.append(a)
    for key in ("content", "dialogue", "family"):
        assert not {a[key] for a in held} & {a[key] for a in calls}
    return calls, held


@lru_cache(None)
def font():
    path = c.check(s.FONT, s.FACE)
    return ImageFont.truetype(str(path), 16, layout_engine=ImageFont.Layout.BASIC)


@lru_cache(maxsize=16384)
def length(text):
    return font().getlength(text)


def split(text, limit):
    """Wrap whole words first. A long unbroken cell is wrapped character by character."""
    lines = []
    current = ""
    n = 0
    for word in text.split():
        gap = length(" ") if current else 0
        if current and n + gap + length(word) > limit:
            lines.append(current)
            current = ""
            n = 0
        if length(word) > limit:
            if current:
                raise ArithmeticError("Invalid wrap")
            for ch in word:
                w = length(ch)
                if w > limit:
                    raise ValueError("Oversize glyph")
                if n + w > limit:
                    lines.append(current)
                    current = ""
                    n = 0
                current += ch
                n += w
        else:
            n += length(word) + (length(" ") if current else 0)
            current += (" " if current else "") + word
    if current:
        lines.append(current)
    assert "".join("".join(lines).split()) == "".join(text.split())
    return lines


def page(row, alphabet):
    table = row["table"]
    prose = [row["pre_text"], row["post_text"]]
    if not all(prose) or not table or not all(any(x.strip() for x in a) for a in prose):
        return "empty", None
    n = len(table[0])
    if (
        n < 1
        or any(len(r) != n for r in table)
        or not any(x.strip() for r in table for x in r)
    ):
        return "shape", None
    if any(
        ord(x) not in alphabet and not x.isspace()
        for arr in [*prose, *table]
        for w in arr
        for x in w
    ):
        return "font", None
    width = WIDTH - PAD * 2
    start = width if n == 1 else int(width * min(0.50, max(0.25, 2.2 / n)))
    sizes = [start] + ([(width - start) // (n - 1)] * (n - 1) if n > 1 else [])
    if min(sizes) < 55:
        return "narrow", None
    sizes[-1] += width - sum(sizes)
    ops = []
    drawings = []

    def words(seq, y):
        for line in split(" ".join(seq), width - 6):
            ops.append((PAD + 3, y, line, PAD + width))
            y += 21
        return y

    y = words(prose[0], PAD) + 9
    for i, cols in enumerate(table):
        wrapped = [split(w, room - 16) for w, room in zip(cols, sizes, strict=True)]
        h = max(max(map(len, wrapped)), 1) * 21 + 8
        left = PAD
        for col, room in zip(wrapped, sizes, strict=True):
            drawings.append(
                (
                    (left, y, left + room, y + h),
                    229 if not i else (247 if i % 2 else 255),
                )
            )
            ops.extend(
                (left + 8, y + 4 + 21 * j, a, left + room - 2)
                for j, a in enumerate(col)
            )
            left += room
        y += h
    height = words(prose[1], y + 10) + PAD
    if height * WIDTH > BUDGET:
        return "large", None
    sheet = Image.new("L", (WIDTH, height), 255)
    d = ImageDraw.Draw(sheet)
    for pos, color in drawings:
        d.rectangle(pos, fill=color, outline=160)
    for x, y, line, right in ops:
        box = d.textbbox((x, y), line, font=font(), anchor="lt")
        if box[2] >= right or box[3] > y + 21 or box[0] < 0 or box[1] < 0:
            return "overflow", None
        d.text((x, y), line, font=font(), fill=0, anchor="lt")
    return "ok", sheet


def render():
    train, _ = entries("train")
    previous = {k: set() for k in ("content", "dialogue", "family")}
    for r in train:
        x = address(r)
        for k in previous:
            previous[k].add(x[k])
    val, digest = entries("dev")
    assert len(val) == 421
    # Only enrollment fields survive this projection.
    records = [
        (address(r), {k: r[k] for k in ("pre_text", "post_text", "table")}) for r in val
    ]
    del val
    with TTFont(c.check(s.FONT, s.FACE)) as ft:
        alphabet = set(ft.getBestCmap())
    counts = Counter()
    kept = []
    seen = set()
    with ZipFile(s.PAGES, "x") as z:
        for a, r in sorted(records, key=lambda v: v[0]["rank"]):
            if not clean(a["questions"]):
                counts["format"] += 1
                continue
            reject = next(
                ("training_" + k for k, v in previous.items() if a[k] in v), None
            )
            if reject:
                counts[reject] += 1
                continue
            tags = {(k, a[k]) for k in previous}
            reject = next(("repeat_" + k for k in previous if (k, a[k]) in seen), None)
            if reject:
                counts[reject] += 1
                continue
            reason, sheet = page(r, alphabet)
            if reason != "ok":
                counts[reason] += 1
                continue
            seen.update(tags)
            if len(kept) == 128:
                counts["beyond"] += 1
                continue
            image = png(sheet)
            h = c.digest(image)
            assert h not in z.namelist()
            z.writestr(h, image)
            kept.append(dict(a, source=h, size=list(sheet.size)))
            counts["retained"] += 1
            if len(kept) % 20 == 0:
                print("reports", len(kept), flush=True)
    assert sum(counts.values()) == len(records) and kept
    return kept, digest, counts


def identity(v):
    return dict(
        id=c.digest(v["key"]),
        family=c.digest(v["family"]),
        page=v["source"],
        rank=v["rank"],
        size=v["size"],
        questions=[c.digest(q) for q in v["questions"]],
    )


def sources(pin):
    doc = s.read("panel", pin)
    cases = list(c.consume(s.ledger("source"), doc["roster"]))
    assert doc["cases"] == [identity(r) for r in cases]
    with ZipFile(c.check(s.PAGES, doc["images"])) as z:
        assert sorted(z.namelist()) == sorted(r["source"] for r in cases)
    return cases


def main(pin):
    assert pin == s.RULE
    t, b = s.begin("panel", s.ROOT / "data.py")
    kept, digest, counts = render()
    tr, dev = train_parts()

    def gather(rows):
        return dict(
            n=len(rows),
            families=len(set(r["family"] for r in rows)),
            turns=sum(len(a["questions"]) for a in rows),
            longest=max(len(q) for a in rows for q in a["questions"]),
        )

    total = gather(kept)
    print(dict(counts), total, gather(tr), gather(dev), flush=True)
    s.end(
        "panel",
        t,
        b,
        cases=[identity(a) for a in kept],
        release=s.SRC_REV,
        archive=s.SOURCE,
        train=s.TRAIN,
        dev=digest,
        font=s.FACE,
        enrollment=counts,
        full=total,
        fit=gather(tr),
        calibration=gather(dev),
        images=c.sha(s.PAGES),
        roster=c.rows(s.ledger("source"), kept),
        qualifies=len(kept) >= 48,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
