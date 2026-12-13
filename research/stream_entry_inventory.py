"""Seal page/query addresses and count overlap without fitting a reader."""

from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import unicodedata

import fitz
import numpy as np
from PIL import Image

from research.stream_legend import EVIDENCE, ROOT, sha, read, write
from research.stream_optical_panel import PANEL, PDF
from research.stream_line_data import split

PUBLIC = EVIDENCE / "dictionary-pages"
PRIVATE = ROOT / "dictionary-pages"
BOOKS = ("jin-root", "jin-affix")
PARTS = ("fit", "dev", "test")
PLAN = PUBLIC / "selection.md"
PRIOR = EVIDENCE / "optical-panel.json"


def editorial(book):
    slug = book.removeprefix("jin-")
    return Path.home() / (
        "Nutstore Files/Share/LLMRAG/vocabulary-dictionaries-editorial-polish/"
        f"english-{slug}-dictionary-jin/new-color-editorial-version/output/json/entries-editorial.jsonl"
    )


def source(book):
    return Path.home() / "Downloads" / PDF[book]


def original(p):
    scale = 1600 / p.rect.width
    pix = p.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csGRAY)
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)


def fingerprint(img):
    return hashlib.sha256(f"{img.width},{img.height}:".encode() + img.tobytes()).hexdigest()


def clip(img, box):
    return img.crop(tuple(int(x * s) for x, s in zip(box, img.size * 2, strict=True)))


def valid(b):
    return b and len(b) == 4 and 0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1


def inspect_record(r):
    word = r.get("headword") or ""
    if not re.fullmatch("[a-z]{3,18}", word):
        return "word"
    b = r.get("cell_bboxes") or []
    c = r.get("cells") or []
    if len(b) != 2 or not all(map(valid, b)) or len(c) != 2 or not all(c):
        return "cells"
    left = unicodedata.normalize("NFKC", c[0]).strip().splitlines()
    if len(left) not in (1, 2) or not left[0].startswith(word):
        return "heading_lines"
    if any(
        not (ch.isspace() or unicodedata.category(ch)[0] in ("S", "P")) for ch in left[0][len(word) :]
    ):
        return "heading_suffix"
    if len(left) == 2:
        pron = left[1].strip()
        if re.search("[a-zA-Z]+", pron) and not re.fullmatch(r"(\[.*?\]|/.*?/|\(.*?\))", pron):
            return "unbracketed"
    if not re.search("[\u3400-\u9fff]", c[1]) or len(re.sub(r"\s", "", c[1])) < 8:
        return "clue"
    a, y, z, e = b[0]
    s, t, rgt, bt = b[1]
    if (
        a > 0.25
        or z >= 0.40
        or s >= 0.45
        or s < z
        or rgt - s < 0.20 - 1e-10
        or abs(y - t) > 0.020 + 1e-10
    ):
        return "lanes"
    if not (0.004 - 1e-10 <= e - y <= 0.060 + 1e-10 and 0.008 - 1e-10 <= bt - t <= 0.22 + 1e-10):
        return "heights"
    return None


def collide(a, b):
    h = min(a[3], b[3]) - max(a[1], b[1])
    return h > min(a[3] - a[1], b[3] - b[1]) * 0.2 + 1e-10


def select(rows):
    keep = []
    for r in rows:
        if not any(
            s is not r and (s["word"] == r["word"] or collide(r["right"], s["right"])) for s in rows
        ):
            keep.append(r)
    return sorted(keep, key=lambda r: r["left"][1])


def scan(book):
    pages = defaultdict(list)
    words = defaultdict(set)
    trace = {s: Counter() for s in PARTS}
    with editorial(book).open() as stream:
        for index, line in enumerate(stream):
            r = json.loads(line)
            i = int(r["source_page"])
            if i <= 10:
                continue
            counts = trace[split(i)]
            counts["total"] += 1
            words[i].update(
                re.findall(
                    "[a-z]+", unicodedata.normalize("NFKC", (r.get("cells") or [""])[0] or "").lower()
                )
            )
            if r.get("headword"):
                words[i].add(r["headword"].lower())
            reason = inspect_record(r)
            if reason:
                counts["out_" + reason] += 1
                continue
            left, right = r["cell_bboxes"]
            pages[i].append(dict(index=index, word=r["headword"], left=left, right=right))
    records = []
    for i, rows in sorted(pages.items()):
        eligible = select(rows)
        counts = trace[split(i)]
        counts["out_overlap_or_duplicate"] += len(rows) - len(eligible)
        counts["rows"] += len(eligible)
        records.append(dict(book=book, page=i, rows=eligible, heads=sorted(words[i])))
    return records, trace


def partition(records):
    seen = set()
    data = {}
    for part in PARTS:
        current = [p for p in records if split(p["page"]) == part]
        new = set()
        kept = []
        for p in current:
            answers = []
            for r in p["rows"]:
                word = r["word"]
                if part == "fit" or (word not in new and word not in seen):
                    answers.append(r.copy())
                new.add(word)
            if len(answers) >= 2:
                kept.append({**p, "rows": answers})
        data[part] = kept
        seen.update(new)
    return data


def donors(pages):
    queries = [(p, r) for p in pages for r in p["rows"]]
    n = len(queries)
    for i, (p, r) in enumerate(queries):
        present = set(p["heads"])
        cand = [
            (abs(len(row["word"]) - len(r["word"])), (j - i) % n, j)
            for j, (q, row) in enumerate(queries)
            if q["book"] == p["book"] and q["page"] != p["page"] and row["word"] not in present
        ]
        if cand:
            q, row = queries[min(cand)[-1]]
            r["missing"] = dict(word=row["word"], page=q["page"], index=row["index"])
        else:
            r["missing"] = None


def process(pin):
    from research.emit_stream_inline import cpu, receipt

    start = time.perf_counter()
    cg = cpu()
    if sha(PLAN) != pin or (PUBLIC / "inventory.json").exists():
        raise ValueError("plan or existing inventory")
    prev = read(PRIOR)
    inputs = {}
    traces = {}
    records = []
    for b in BOOKS:
        for name, f in [(b, source(b)), (b + "-editorial", editorial(b))]:
            inputs[name] = sha(f)
            assert prev["files"][name] == inputs[name]
        pages, traces[b] = scan(b)
        records.extend(pages)
    roster = partition(records)
    panels = {}
    for part in ("dev", "test"):
        path = PANEL / (part + ".json")
        assert sha(path) == prev[part]["ledger"]
        panels[part] = read(path)
        donors(roster[part])
    counts = {}
    previous = set()
    prior_crops = set()
    separate = {}
    for part, pages in roster.items():
        here = set()
        here_crops = set()
        totals = {}
        for book in BOOKS:
            subset = [p for p in pages if p["book"] == book]
            rows = [r for p in subset for r in p["rows"]]
            old = [x for panel in panels.values() for x in panel if x["group"] == book]
            op = {x["loc"]["page"] for x in old}
            oh = {x["loc"]["index"] for x in old}
            totals[book] = dict(
                pages=len(subset),
                queries=len(rows),
                heads=len({r["word"] for r in rows}),
                prior_pages=sum(p["page"] in op for p in subset),
                prior_questions=sum(r["index"] in oh for r in rows),
                no_donor=sum(not r.get("missing") for r in rows) if part != "fit" else None,
            )
            with fitz.open(source(book)) as doc:
                for j, p in enumerate(subset):
                    img = original(doc[p["page"] - 1])
                    p["size"] = img.size
                    p["pixels"] = fingerprint(img)
                    here.add(p["pixels"])
                    for r in p["rows"]:
                        r["heading"] = fingerprint(clip(img, r["left"]))
                        r["answer"] = fingerprint(clip(img, r["right"]))
                        here_crops.add(r["heading"])
                    if not j:
                        print(part, book, len(subset), len(rows), flush=True)
                    if part == "fit":
                        cache = PRIVATE / "fit" / (book + f"-{p['page']}.npy")
                        cache.parent.mkdir(parents=True, exist_ok=True)
                        np.save(cache, np.asarray(img.resize((640, 1024), Image.Resampling.LANCZOS)))
                        p["cache_sha256"] = sha(cache)
                    del img
        separate[part] = dict(
            page_overlap=len(previous & here), heading_overlap=len(prior_crops & here_crops)
        )
        previous.update(here)
        prior_crops.update(here_crops)
        counts[part] = totals
        write(PRIVATE / (part + ".json"), pages)
    gates = dict(
        fit=sum(x["pages"] for x in counts["fit"].values()) >= 200,
        held=all(
            x["pages"] >= 8 and x["queries"] >= 40 for s in ("dev", "test") for x in counts[s].values()
        ),
        no_identical=not any(sum(x.values()) for x in separate.values()),
        missing=all(not x["no_donor"] for s in ("dev", "test") for x in counts[s].values()),
    )
    result = dict(
        policy_sha256=pin,
        source=sha(Path(__file__)),
        inputs=inputs,
        old_panel=sha(PRIOR),
        exclusions=traces,
        counts=counts,
        overlap=separate,
        ledgers={s: sha(PRIVATE / (s + ".json")) for s in PARTS},
        gates=gates,
        qualified=all(gates.values()),
        cost=receipt(cg, start),
    )
    write(PUBLIC / "inventory.json", result)
    print(gates, flush=True)


if __name__ == "__main__":
    process(sys.argv[1])
