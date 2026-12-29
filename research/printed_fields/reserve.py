"""Source qualification, geometry and query images only. No predictions."""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED, ZipInfo
import json
import re
import sqlite3

import fitz
import numpy as np

from equisymbol.document_eye import pages
from equisymbol.visual_dialogue import print_run, ink
from radial.stream_folio import png
from research.reading_paths import roster
from . import study as f
from .study import b, c, ed, prev

STAGE = "sources"
ROOT = Path.home() / "Nutstore Files/Share/LLMRAG"
OLD = ROOT / "word-origins-pdf2tex/json/entries.jsonl"
INSPECT = "initial"
QUESTIONS = (
    "What date code is printed for ‘{}’?",
    "Which date appears beside ‘{}’ in the dictionary?",
)


def records(k):
    if k == "ayto":
        return OLD
    return (
        ROOT
        / "vocabulary-dictionaries-editorial-polish"
        / ("english-" + k[4:] + "-dictionary-jin")
        / "new-color-editorial-version/output/json/entries-editorial.jsonl"
    )


def address_map(k, digest):
    path = c.check(roster.database(k), digest)
    pages_by_name = defaultdict(set)
    with sqlite3.connect("file:" + str(path) + "?mode=ro&immutable=1", uri=True) as db:
        for word, ref in db.execute(
            "SELECT head, locator FROM text WHERE kind='entry'"
        ):
            if word and re.fullmatch("[A-Za-z]{5,16}", word):
                pages_by_name[word.lower()].update(json.loads(ref)["pages"])
    return {name: next(iter(p)) for name, p in pages_by_name.items() if len(p) == 1}


def old_pages(base, extra):
    pages = {k: set(base["books"][k]["sample"]) for k in f.NAMES}
    heads = set()
    for a in list(b.rows(base, ed.HEADINGS)) + prev.rows(extra, roster.HEAD):
        pages[a["edition"]].add(a["page"])
        heads.add(a["head"])
    for a in extra["locations"]:
        if a["edition"] in pages:
            pages[a["edition"]].add(a["page"])
    return pages, heads


def rect(a, width, height):
    values = [
        float(x / y) for x, y in zip(a, (width, height, width, height), strict=True)
    ]
    if not (0 <= values[0] < values[2] <= 1 and 0 <= values[1] < values[3] <= 1):
        raise ValueError("Outside displayed page")
    return values


def ayto(first, word, date, page):
    # Source labels only. A small white layer in some prints carries index text.
    spans = [
        s for line in first.get("lines", []) for s in line["spans"] if s.get("chars")
    ]

    def spelling(s):
        return "".join(g["c"] for g in s["chars"])

    spans = [s for s in spans if spelling(s).strip() and s["color"] != 0xFFFFFF]
    if (
        not spans
        or spans[0]["font"] != "Helvetica-Bold"
        or spelling(spans[0]).strip() != word
    ):
        return None
    head = rect(spans[0]["bbox"], *page)
    values = [g for s in spans[1:] for g in s["chars"]][:32]
    text = "".join(g["c"] for g in values)
    hit = re.match(r"\s*\[\s*(OE|[0-9]{2})\s*\]", text)
    code = None
    tag = None
    if hit and hit[1] == str(date):
        positions = np.array([g["bbox"] for g in values[hit.start(1) : hit.end(1)]])
        x, y = positions.min(0)[:2]
        r, s = positions.max(0)[2:]
        if x >= spans[0]["bbox"][2] - 0.5 and abs(y - spans[0]["bbox"][1]) <= 4:
            tag = rect((x, y, r, s), *page)
            code = hit[1]
    return dict(box=head, code=code, tag=tag)


def band(image, cell):
    # Same first continuous dark band as the earlier physical strip audit.
    h, w = image.shape
    x, y, r, s = (np.asarray(cell) * [w, h, w, h]).astype(int)
    if not (0 <= x < r <= w and 0 <= y < s <= h):
        return None
    x, y = max(0, x - 2), max(0, y - 1)
    tile = image[y : s + 2, x : r + 2]
    if min(tile.shape) < 3:
        return None
    fg = tile < min(180, np.percentile(tile, 90) - 38)
    valid = fg.sum(1) >= 2
    boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    for t, z in boundaries:
        if z - t >= 5 and fg[t:z].sum() >= 18:
            t = max(0, t - 1)
            z = min(len(tile), z + 1)
            cols = np.flatnonzero(fg[t:z].any(0))
            lo = max(0, int(cols[0]) - 1)
            hi = min(tile.shape[1], int(cols[-1]) + 2)
            return rect((x + lo, y + t, x + hi, y + z), w, h)
    return None


def geometry(k, sheet, units):
    if k == "ayto":
        spans = {b["number"]: b for b in sheet.get_text("rawdict", flags=0)["blocks"]}
        for word, src in units:
            blocks = src.get("source_blocks") or []
            if not blocks or blocks[0]["page"] != sheet.number + 1:
                continue
            cell = ayto(
                spans.get(blocks[0]["block"], {}),
                word,
                src["date_label"],
                (sheet.rect.width, sheet.rect.height),
            )
            if cell:
                yield word, cell
    else:
        ratio = 1600 / sheet.rect.width
        tex = sheet.get_pixmap(
            matrix=fitz.Matrix(ratio, ratio), colorspace=fitz.csGRAY, alpha=False
        )
        image = np.frombuffer(tex.samples, np.uint8).reshape(tex.height, tex.width)
        for word, src in units:
            boxes = src.get("cell_bboxes") or []
            parts = src.get("cells") or []
            if not boxes or not boxes[0] or not parts or not parts[0]:
                continue
            line = next((s.strip() for s in parts[0].splitlines() if s.strip()), "")
            if not re.fullmatch(re.escape(word) + r"\s*[*＊]*", line):
                continue
            head = band(image, boxes[0])
            if head:
                yield word, dict(box=head, tag=None, code=None)


def examples(key, report):
    roi = address_map(key, report["headers"][key]["database"])
    by_page = defaultdict(list)
    seen = Counter()
    with records(key).open() as source:
        for row in map(json.loads, source):
            w = row.get("headword") or ""
            if w not in roi:
                continue
            seen[w] += 1
            p = (
                (row.get("source_pages") or [None])[0]
                if key == "ayto"
                else row["source_page"]
            )
            if p == roi[w]:
                by_page[p].append((w, row))
    with fitz.open(f.pdf(key)) as pdf:
        for num, units in sorted(by_page.items()):
            for name, addr in geometry(key, pdf[num - 1], units):
                if seen[name] == 1:
                    yield dict(key=key, word=name, page=num, **addr)


def choose(key, entries, old, used, n):
    def page_rank(p):
        return c.digest(f"PairedInk1/{key}/{p}")

    def word_rank(d):
        return c.digest(f"PairedInk1/{key}/{d['page']}/{d['word']}")

    available = defaultdict(list)
    for x in entries:
        if x["page"] in old or x["word"] in used:
            continue
        if key == "ayto" and x["code"] is None:
            continue
        available[x["page"]].append(x)
    eligible = 0
    output = []
    for page in sorted(available, key=page_rank):
        ordered = sorted(available[page], key=word_rank)
        if key == "ayto":
            pick = next(
                ([a, b] for a, b in combinations(ordered, 2) if a["code"] != b["code"]),
                None,
            )
            if not pick:
                continue
        else:
            pick = ordered[:1]
        if eligible < n:
            output += [
                dict(x, cluster=eligible, position=j) for j, x in enumerate(pick)
            ]
        eligible += 1
    return output, eligible


def render(text, other):
    if other:
        return ink.snapshot(text, serif=True, damage=other)
    glyphs = pages.unwrap(text, 96)
    return pages.matte(print_run.proof(glyphs, width=1024, margin=0, leading=4)[0])


def prompts(keys, bank):
    seen = set()
    i = 0
    for row in keys:
        token = row["word"]
        cases = [("entry", token)]
        if row["key"] == "ayto":
            question = QUESTIONS[row["cluster"] % len(QUESTIONS)].format(token)
            cases.append(("date", question))
        for task, body in cases:
            for condition, damage in [
                ("normal", 0),
                ("other", 1 + row["cluster"] % 26),
            ]:
                q = render(body, damage)
                blob = png(q)
                identity = c.digest(blob)
                if identity not in seen:
                    bank.writestr(
                        ZipInfo(identity + ".png"), blob, compress_type=ZIP_STORED
                    )
                    seen.add(identity)
                yield dict(
                    i=i,
                    id=row["id"],
                    edition=row["key"],
                    task=task,
                    face=condition,
                    damage=damage,
                    question=body,
                    sha=identity,
                    rgb=pages.identity(q),
                )
                i += 1


def page_record(page, r, code):
    a = page.width
    b = page.height
    box = r[code]
    left, t, u, v = map(round, (box[0] * a, box[1] * b, box[2] * a, box[3] * b))
    if not (0 <= left < u <= a and 0 <= t < v <= b):
        raise ValueError("Invalid physical reference")
    return (left, t, u, v)


def sample(k, keys):
    from equisymbol.document_eye import library

    marked = keys[:2]
    proofs = []
    with library.pdf(library.source(f.pdf(k))) as doc:
        for r in marked:
            img = library.render(doc, r["page"] - 1)
            crop = page_record(img, r, "box")
            a, t, u, v = crop
            sample = img.crop(
                (
                    max(0, a - 28),
                    max(0, t - 34),
                    min(img.width, u + 165),
                    min(img.height, v + 55),
                )
            )
            key = f'{INSPECT}-{k}-{r["id"]}.png'
            proofs.append((key, png(sample)))
    return proofs


def main():
    t, bind = f.begin(
        STAGE,
        f.R / "reserve.py",
        prev.path("roster"),
        b.path("editions"),
        ed.SOURCES,
        ed.b.R / "editions.py",
        prev.R / "roster.py",
        prev.R / "study.py",
        b.R / "study.py",
        f.S / "pages.py",
        f.S / "library.py",
        "equisymbol/visual_dialogue/ink.py",
    )
    primary, new = f.history()
    earlier, exclude = old_pages(primary, new)
    info = {}
    pool = {}
    refs = []
    used = set(exclude)
    proofs = []
    for k in f.NAMES:
        doc = f.pdf(k)
        digest = c.sha(records(k))
        pool[k] = list(examples(k, new))
        assert c.sha(records(k)) == digest
        rows, count = choose(k, pool[k], earlier[k], used, 64 if k == "ayto" else 80)
        taken = {r["page"] for r in rows}
        assert all(x["word"] not in used for x in rows)
        used.update(x["word"] for x in rows)
        for r in rows:
            r["id"] = len(refs)
            refs.append(r)
        assert not taken.intersection(earlier[k])
        info[k] = dict(
            pdf=c.sha(doc),
            editorial=digest,
            book_pages=primary["books"][k]["pages"],
            candidates=count,
            held_pages=len(taken),
            held=len(rows),
            teaching_pages=len(earlier[k]),
            excluded_heads=len(exclude),
            training_dropped=0,
        )
        proofs += sample(k, rows)
        print(k, len(rows), count, flush=True)
    held = {r["word"] for r in refs}
    assert held.isdisjoint(exclude) and len(held) == len(refs)
    fit = []
    for k in f.NAMES:
        available = [x for x in pool[k] if x["page"] in earlier[k]]
        keep = [x for x in available if x["word"] not in held]
        counts = Counter(x["page"] for x in keep)
        info[k].update(
            training_dropped=len(available) - len(keep),
            labeled_pages=len(counts),
            fit=len(keep),
            tags=sum(r["code"] is not None for r in keep),
        )
        fit.extend(keep)
    assert {r["word"] for r in fit}.isdisjoint(held)
    assert not {(r["key"], r["page"]) for r in fit}.intersection(
        (x["key"], x["page"]) for x in refs
    )
    paths = {}
    paths.update(
        {k: c.install(f.W / k, lambda fd: fd.write(blob)) for k, blob in proofs}
    )
    paths.update(
        {
            f.TRAIN: c.rows(f.W / f.TRAIN, fit),
            f.FAMILIES: c.rows(f.W / f.FAMILIES, refs),
        }
    )
    inputs = []

    def write(file):
        with ZipFile(file, "w") as archive:
            inputs.extend(prompts(refs, archive))

    paths[f.VIEWS] = c.install(f.W / f.VIEWS, write)
    paths[f.INPUTS] = c.rows(f.W / f.INPUTS, inputs)
    good = all(info[k]["held_pages"] >= (32 if k == "ayto" else 48) for k in f.NAMES)
    check = dict(files=paths)
    for values, base in [(fit, f.TRAIN), (inputs, f.INPUTS), (refs, f.FAMILIES)]:
        assert f.rows(check, base) == values
    f.publish(
        STAGE,
        t,
        bind,
        books=info,
        questions=len(inputs),
        files=paths,
        roster=f.RESERVED,
        qualified=good,
        old_headings=len(exclude),
    )


if __name__ == "__main__":
    main()
