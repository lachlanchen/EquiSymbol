"""A target-free transfer roster and unambiguous training spans in visual units."""

from collections import Counter
import sys
from pathlib import Path
from io import BytesIO
import unicodedata

import cv2
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from equisymbol import scan_pixels
from equisymbol.visual_dialogue import ink
from research.visual_dialogue import common as c
from research.document_reading import projection, geometry
from . import validation

OUT = c.BASE / "reading-field"
HOME = c.HOME / "reading-field"
SOURCE = Path("research/reading_field")
STORE = validation.SOURCE.parent / "learning"
PROJECT = "0f3ee211336b715172c28894caadda73aacacb0ea3e7b2b2f9f1524086788271"
INDICES = ("train", "transfer")


def fmt(v):
    return " ".join(unicodedata.normalize("NFKC", v).casefold().split())


def rank(role, i):
    return c.digest(f"1200410/{role}/{int(i)}"), int(i)


def picture(raw):
    with Image.open(BytesIO(raw)) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


def transfer():
    seen = set()
    index = 0
    for p in validation.shards():
        with pq.ParquetFile(p) as t:
            for sample in t.iter_batches(
                batch_size=4, columns=list(validation.FIELDS), use_threads=False
            ):
                for x in sample.to_pylist():
                    assert set(x) == set(validation.FIELDS) and x["data_split"] == "val"
                    q = str(x["questionId"])
                    assert q not in seen and x["question"].strip()
                    raw = x["image"]["bytes"]
                    visual = picture(raw)
                    row = dict(
                        index=index,
                        id=q,
                        question=x["question"],
                        encoded=c.digest(raw),
                        rgb=ink.visual_hash(visual),
                        size=list(visual.size),
                        pixels=scan_pixels.fingerprint(scan_pixels.picture(raw)),
                    )
                    seen.add(q)
                    index += 1
                    yield row, raw
    assert len(seen) == 2801


def spans(words, answers):
    tokens = [fmt(v) for v in words]
    accepted = set()
    for answer in {fmt(a) for a in answers if fmt(a)}:
        first = answer.split()[0]
        for i, w in enumerate(tokens):
            if not w or w.split()[0] != first:
                continue
            join = w
            for j in range(i, min(len(tokens), i + 24)):
                if j != i:
                    if not tokens[j]:
                        break
                    join += " " + tokens[j]
                if join == answer:
                    accepted.add((i, j + 1))
                if len(join) >= len(answer) or not answer.startswith(join):
                    break
    return sorted(accepted)


def eligible(question):
    return bool(
        question.strip() and "<|" not in question and len(question.encode()) <= 1024
    )


def build(train_order, forbidden):
    info = {r["page"]: r for r in train_order}
    assert len(info) == len(train_order)
    labels = geometry.texts()
    assert sum(map(len, labels.values())) == 39463
    counts = Counter()
    pool = []
    for page, geometry_info in projection.transcripts():
        mark = info.pop(page)
        assert list(geometry_info["size"]) == mark["size"]
        counts["pages"] += 1
        questions = labels.pop(page)
        if mark["fold"] != "training":
            counts["reserved"] += 1
            continue
        if any(mark[key] in forbidden[key] for key in forbidden):
            counts["image_collision"] += 1
            continue
        candidates = []
        for q in questions:
            indices = spans(geometry_info["words"], q["answers"])
            counts["questions"] += 1
            if not eligible(q["question"]):
                counts["unsupported"] += 1
            elif len(indices) != 1:
                counts["ambiguous" if indices else "absent"] += 1
            else:
                counts["qualified"] += 1
                candidates.append((rank("question", q["questionId"]), q, indices[0]))
        if candidates:
            _, q, (i, j) = min(candidates, key=lambda v: v[0])
            boxes = geometry_info["rectangles"][i:j].tolist()
            assert len(boxes) == j - i and 0 < j - i <= 24
            pool.append(
                dict(
                    page=page,
                    index=mark["index"],
                    document=mark["document"],
                    encoded=mark["encoded"],
                    pixels=mark["pixels"],
                    size=mark["size"][::-1],
                    id=int(q["questionId"]),
                    question=q["question"],
                    boxes=boxes,
                    span=[i, j],
                )
            )
        if len(pool) % 1000 == 0 and candidates:
            print("eligible pages", len(pool), flush=True)
    assert not info and not labels
    counts["eligible_pages"] = len(pool)
    chosen = sorted(pool, key=lambda r: rank("page", r["page"]))[:4096]
    return sorted(chosen, key=lambda r: r["index"]), counts


def collect(plan, method):
    t = c.start()
    cv2.setNumThreads(1)
    c.check(OUT / "protocol.md", plan)
    c.check(OUT / "material.md", method)
    pins = c.pins(
        [
            OUT / f
            for f in ("protocol.md", "material.md", "infographics.json", "source.json")
        ]
        + [
            SOURCE / f
            for f in ("__init__.py", "material.py", "validation.py", "fetch.py")
        ]
        + [
            Path("research/document_reading") / name
            for name in (
                "training_words.py",
                "archives.py",
                "geometry.py",
                "projection.py",
            )
        ]
        + [
            projection.OUT,
            "equisymbol/scan_pixels.py",
            "equisymbol/visual_dialogue/ink.py",
            *c.BASE_SOURCE,
        ]
    )
    projection.check(PROJECT, ("order.jsonl.gz",))
    evaluation = [row for row, raw in transfer()]
    assert len(evaluation) == 2801
    print("documents", len({r["rgb"] for r in evaluation}), flush=True)
    roster = list(projection.order())
    exclusion = {k: {r[k] for r in evaluation} for k in ("encoded", "pixels")}
    chosen, counts = build(roster, exclusion)
    assert len(chosen) == min(4096, counts["eligible_pages"]) and chosen
    wording = {fmt(r["question"]) for r in chosen}
    c.verify(pins)
    for r in (chosen, evaluation):
        assert len({x["id"] for x in r}) == len(r)
    files = {
        k: c.rows(HOME / (k + ".jsonl.gz"), records)
        for k, records in zip(INDICES, (chosen, evaluation), strict=True)
    }
    summary = dict(
        training=len(chosen),
        distinct_docs=len({r["document"] for r in chosen}),
        boxes=sum(len(r["boxes"]) for r in chosen),
        transfer=len(evaluation),
        pictures=len({r["rgb"] for r in evaluation}),
        repeated_wording=sum(fmt(r["question"]) in wording for r in evaluation),
        training_candidates=counts,
    )
    print(summary, flush=True)
    print(
        c.save(
            OUT / "material.json",
            dict(
                plan=plan,
                method=method,
                bindings=pins,
                files=files,
                summary=summary,
                projection=PROJECT,
                cost=c.cost(t),
            ),
        )
    )


def roster(pin, group):
    rec = c.read(OUT / "material.json", pin)
    c.verify(rec["bindings"])
    assert group in INDICES
    return list(c.consume(HOME / (group + ".jsonl.gz"), rec["files"][group]))


def originals(pin, group):
    rows = roster(pin, group)
    if group == "transfer":
        for (r, data), item in zip(transfer(), rows, strict=True):
            if r != item:
                raise ValueError("Question, address or image changed")
            yield item, data
    else:
        needed = {r["page"]: r for r in rows}
        for doc, name, data, digest in projection.training():
            if doc not in needed:
                continue
            item = needed.pop(doc)
            if name != item["document"] or item["encoded"] != digest:
                raise ValueError("Different source page")
            if item["pixels"] != scan_pixels.fingerprint(scan_pixels.picture(data)):
                raise ValueError("Different pixels")
            if list(picture(data).size) != item["size"]:
                raise ValueError("Shape changed")
            yield item, data
        assert not needed


if __name__ == "__main__":
    collect(*sys.argv[1:])
