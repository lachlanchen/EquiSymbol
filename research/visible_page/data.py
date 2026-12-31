"""Qualify both study populations. No reference answers or OCR enter the export."""

from collections import Counter, defaultdict
from itertools import zip_longest
import sys
from zipfile import ZipFile

import pymupdf as fitz
from equisymbol import visible_pdf as v
from . import study as s
from .study import c


def normalized(value):
    return "".join(ch for ch in value.casefold() if ch.isalnum())


def order(kind, name):
    return c.digest(("\n".join(("visible-page-20270104", kind, name))).encode())


def name(uid):
    return f"dev/{uid}.pdf"


def original(z, uid):
    data = z.read(name(uid))
    if not 0 < len(data) <= 64 << 20:
        raise ValueError("Unexpected PDF size")
    return data


def projection(z, uid):
    with fitz.open(stream=original(z, uid), filetype="pdf") as doc:
        assert len(doc) == 1
        return c.digest(v.pixels(v.render(doc)))


def collect():
    """Take only identifiers, file membership, page count, type and question."""
    train = c.read(s.TRAIN, s.ART[s.TRAIN])
    dev = c.read(s.DEV, s.ART[s.DEV])
    trained = {d["doc"]["source"] for d in train}
    old = {d["doc"]["uid"] for d in train}
    asked = {normalized(q["question"]) for d in train for q in d["questions"]}
    seen = set()
    counts = Counter(train=len(train), dev=len(dev), train_sources=len(trained))
    origin = {d["doc"]["source"] for d in dev}
    counts.update(dev_sources=len(origin), common_sources=len(origin & trained))
    strict = []
    by_source = defaultdict(list)
    with ZipFile(s.PAGES) as z:
        assert len(z.namelist()) == len(set(z.namelist()))
        for record in dev:
            doc = record["doc"]
            uid = doc["uid"]
            source = doc["source"]
            assert uid not in seen
            seen.add(uid)
            with fitz.open(stream=original(z, uid), filetype="pdf") as pdf:
                physical = len(pdf)
            counts["reported_single_but_multiple"] += int(
                physical > 1 and doc["page"] == 1
            )
            questions = []
            for q in record["questions"]:
                if q["answer_type"] != "arithmetic":
                    continue
                counts["arithmetic"] += 1
                if normalized(q["question"]) in asked:
                    counts["train_question"] += 1
                else:
                    questions.append(
                        (order("question", q["uid"]), q["uid"], q["question"])
                    )
            if uid in old:
                counts["train_uid"] += 1
            elif physical != 1:
                counts["multiple"] += 1
            elif not questions:
                counts["no_new_question"] += 1
            elif source not in trained:
                strict.append((source, uid))
            else:
                by_source[source].append(
                    (order("extract", uid), uid, sorted(questions))
                )
        counts.update(strict=len(strict), strict_sources=len(set(k for k, _ in strict)))
        assert counts["strict"] == counts["strict_sources"] == 1
        names = sorted(by_source, key=lambda key: order("source", key))
        counts["overlap_sources_before_repeats"] = len(names)
        counts["overlap_before_repeats"] = sum(len(g) for g in by_source.values())
        items = []
        previous = set()
        prints = set()
        for row in zip_longest(*(sorted(by_source[k]) for k in names)):
            for source, document in zip(names, row, strict=True):
                if document is None:
                    continue
                if len(items) == 160:
                    counts["limit"] += 1
                    continue
                _, uid, questions = document
                chosen = next(
                    (a for a in questions if normalized(a[-1]) not in previous), None
                )
                if not chosen:
                    counts["duplicate_wording"] += 1
                    continue
                image = projection(z, uid)
                if image in prints:
                    counts["duplicate_image"] += 1
                    continue
                prints.add(image)
                _, qid, question = chosen
                previous.add(normalized(question))
                items.append(
                    dict(
                        ordinal=len(items),
                        source=c.digest(source.encode()),
                        document=uid,
                        question=qid,
                        text=question,
                        prompt=c.digest(question.encode()),
                        pdf=c.digest(original(z, uid)),
                        render=image,
                    )
                )
        for n, row in enumerate(items):
            row["donor"] = next(
                (n + i) % len(items)
                for i in range(1, len(items))
                if row["source"] != items[(n + i) % len(items)]["source"]
            )
        counts.update(
            sources=len(set(row["source"] for row in items)), pages=len(items)
        )
        assert sum(
            counts[k]
            for k in (
                "multiple",
                "no_new_question",
                "strict",
                "overlap_before_repeats",
                "train_uid",
            )
        ) == len(dev)
        assert (
            sum(
                counts[k]
                for k in ("duplicate_image", "duplicate_wording", "limit", "pages")
            )
            == counts["overlap_before_repeats"]
        )
    return dict(counts), items


def public(items):
    return [{k: y for k, y in x.items() if k != "text"} for x in items]


def dataset(pin):
    panel = s.read("panel", pin)
    rows = list(c.consume(s.SOURCES, panel["samples"]))
    assert public(rows) == panel["cases"]
    for n, r in enumerate(rows):
        assert r["ordinal"] == n and c.digest(r["text"].encode()) == r["prompt"]
        d = r["donor"]
        assert 0 <= d < len(rows) and rows[d]["source"] != r["source"]
    return panel, rows


def main(pin):
    assert pin == s.FOLLOW
    start, b = s.begin("panel", s.PDF, s.ROOT / "data.py")
    b.update({str(path): digest for path, digest in s.ART.items()})
    c.verify(b)
    numbers, items = collect()
    assert not s.SOURCES.exists()
    assert len(items) > 0 and len(set(r["question"] for r in items)) == len(items)
    samples = c.rows(s.SOURCES, items)
    assert list(c.consume(s.SOURCES, samples)) == items
    print(numbers, flush=True)
    s.end(
        "panel",
        start,
        b,
        revision=s.REVISION,
        strict_qualified=False,
        pdf_engine=fitz.VersionBind,
        samples=samples,
        counts=numbers,
        cases=public(items),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
