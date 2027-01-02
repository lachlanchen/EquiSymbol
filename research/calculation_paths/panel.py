"""Publish only study counts. Reprint the two earlier panels byte for byte."""

from collections import Counter
from io import BytesIO
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import pyarrow.parquet as pq
from PIL import Image
from equisymbol.letter_parts.marks import palette
from equisymbol.paired_stream import PairedStrip
from equisymbol.written_numbers.forms import tidy
from research.print_reading import fetch
from research.written_numbers import panel as previous, sources, study as older
from research.written_numbers.panel import (
    contents,
    push,
    fonts,
    picture,
    FALLBACK,
    FACES,
    PIXELS,
    QUESTIONS,
    LABELS,
)
from . import study as s
from .study import c

CODE = [
    s.R / "panel.py",
    *previous.CODE,
    previous.s.R / "sources.py",
    "research/print_reading/fetch.py",
]


def source():
    f = c.check(fetch.location("en"), fetch.FILES["en"][2])
    assert f.stat().st_size == fetch.FILES["en"][1]
    data = pq.read_table(f, columns=["question", "answer"], use_threads=False)
    assert len(data) == 1319
    for i, row in enumerate(data.to_pylist()):
        q = tidy(row["question"])
        yield (
            dict(
                key=f"main.{i}",
                corpus="main",
                group=sources.identifier(q),
                instance=0,
                index=i,
                language="en",
                text=q,
                source=c.digest(q),
                template=sources.identifier(q),
            ),
            sources.number(row["answer"]),
        )
    questions, keys, _, _ = sources.population()
    for q, k in zip(questions, keys, strict=True):
        assert q["key"] == k["key"]
        if q["corpus"] in {"symbolic", "zh"}:
            yield q, k["answer"]


def main(pin):
    assert pin == s.PLAN
    old = older.read("panel", s.COHORT)
    fit = older.read("course", s.COURSE)
    t, b = s.begin(
        "panel",
        *CODE,
        FALLBACK,
        *sources.PINS,
        *(v[0] for v in FACES.values()),
        older.path("panel"),
        older.path("course"),
        fetch.location("en"),
    )
    ids = {q["identity"] for q in older.rows(fit, "lessons.gz")}
    assert len(ids) == 7372
    qs, keys = [], []
    overlap = Counter()
    for row, value in source():
        row["fit_overlap"] = sources.identifier(row["text"]) in ids
        overlap[row["corpus"]] += int(row["fit_overlap"])
        qs.append(row)
        keys.append(dict(key=row["key"], answer=value))
    assert len(qs) == len(keys) == len({q["key"] for q in qs}) == s.COUNT
    previous_rows = {q["key"]: q for q in older.rows(old, QUESTIONS)}
    faces = fonts()
    stats = {k: Counter() for k in s.LANGS}
    ledger = []
    seen = set()

    def work(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
            for j, req in enumerate(qs):
                q = req["text"]
                lang = req["language"]
                typed = palette().typed(q)
                assert len(typed) == len(q) and typed == PairedStrip.loads(typed.eqr)
                orig = push(z, seen, typed.eqr, "eqr")
                blank = set(q) - faces[lang].covered
                changed = sum(ch not in faces[lang].known for ch in q)
                stats[req["corpus"]].update(fallback=changed, affected=int(changed > 0))
                stats[req["corpus"]].update(
                    questions=1, marks=len(q), unsupported=int(bool(blank))
                )
                if blank:
                    photo, n = None, 0
                else:
                    raw, n = picture(q, faces[lang], lang)
                    photo = push(z, seen, raw, "png")
                    stats[req["corpus"]].update(images=1, lines=n)
                ledger.append(
                    dict(
                        **req,
                        typed=orig,
                        picture=photo,
                        lines=n,
                        fallback=changed,
                        unprintable=sorted(blank),
                    )
                )
                if (j + 1) % 150 == 0:
                    print("rendered", j + 1, len(seen), flush=True)

    files = {PIXELS: c.install(s.W / PIXELS, work)}
    with ZipFile(s.W / PIXELS) as z:
        assert len(z.namelist()) == len(seen)
        for r in ledger:
            data = contents(z, r["typed"], "eqr")
            assert PairedStrip.loads(data) == palette().typed(r["text"])
            if r["picture"]:
                with Image.open(BytesIO(contents(z, r["picture"], "png"))) as photo:
                    assert photo.mode == "L" and not photo.info
                    photo.verify()

    with ZipFile(older.file(old, PIXELS)) as source_ink, ZipFile(s.W / PIXELS) as now:
        compared = 0
        for row in ledger:
            if row["corpus"] == "main":
                continue
            prior = previous_rows[row["key"]]
            for name, kind in (("picture", "png"), ("typed", "eqr")):
                assert prior[name] == row[name] and prior["source"] == row["source"]
                if prior[name]:
                    assert contents(source_ink, prior[name], kind) == contents(
                        now, row[name], kind
                    )
            compared += 1
    assert compared == 650
    files[QUESTIONS] = c.rows(s.W / QUESTIONS, ledger)
    files[LABELS] = c.rows(s.W / LABELS, keys)
    print(stats, overlap, flush=True)
    s.finish(
        "panel",
        t,
        b,
        files=files,
        stats=stats,
        prior=s.COHORT,
        course=s.COURSE,
        matched_training=overlap,
        groups={
            k: len({v["group"] for v in ledger if v["corpus"] == k}) for k in s.LANGS
        },
        questions=len(qs),
        inventory=palette().signature(),
        repeated=compared,
        source=fetch.FILES["en"][2],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
