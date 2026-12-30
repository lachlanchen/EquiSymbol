"""The same type, image geometry and line breaks as the prior screen test."""

import sys
from contextlib import ExitStack
from zipfile import ZipFile
from PIL import Image
from io import BytesIO
from collections import Counter
from research.reading_volume.print_pages import (
    Type,
    MANIFEST,
    IMAGES,
    SIZE,
    FACE,
    LIMIT,
)
from . import study as s, reserve
from .study import c

from time import perf_counter


def layout(docs, kind, z):
    clock = perf_counter()
    paths = set()
    total = Counter()
    for pos, doc in enumerate(docs):
        body = doc["body"]
        out = []
        cursor = 0
        for rows, png in kind.draw(body):
            key = c.digest(png)
            if key not in paths:
                z.writestr(key, png)
                paths.add(key)
            assert rows[0][0] == cursor
            for a, b in rows:
                assert 0 <= a < b <= len(body)
            cursor = rows[-1][1]
            out.append(dict(key=key, first=rows[0][0], last=cursor, lines=rows))
        assert cursor == len(body)
        total[doc["language"]] += len(out)
        if pos % 8 == 7:
            print(
                "documents",
                pos + 1,
                "images",
                dict(total),
                "seconds",
                round(perf_counter() - clock, 3),
                flush=True,
            )
            assert (s.W / IMAGES).stat().st_size < 6 << 30
        yield dict(
            language=doc["language"], ordinal=doc["ordinal"], key=doc["key"], fields=out
        )


def check(res, docs):
    with ZipFile(s.file(res, IMAGES)) as z:
        present = set()
        n = Counter()
        max_fields = 0
        for row, doc in zip(s.rows(res, MANIFEST), docs, strict=True):
            assert (
                row["key"] == doc["key"]
                and doc["ordinal"] == row["ordinal"]
                and row["language"] == doc["language"]
            )
            expected = 0
            max_fields = max(max_fields, len(row["fields"]))
            for f in row["fields"]:
                assert f["first"] == expected and f["last"] <= expected + LIMIT
                for x, y in f["lines"]:
                    assert x == expected and y > x
                    expected = y
                assert expected == f["last"]
                data = z.read(f["key"])
                assert c.digest(data) == f["key"]
                with Image.open(BytesIO(data)) as pic:
                    assert pic.mode == "L" and pic.size == SIZE
                    pic.verify()
                present.add(f["key"])
                n[doc["language"]] += 1
            assert expected == len(doc["body"])
        assert set(z.namelist()) == present and len(z.infolist()) == len(present)
    return dict(images=n, distinct=len(present), longest=max_fields)


def main(pin):
    t, b = s.begin(
        "render",
        s.R / "render.py",
        s.R / "reserve.py",
        FACE,
        c.check(s.path("source"), pin),
    )
    inputs = s.read("source", pin)
    docs = list(s.rows(inputs, reserve.DATA))
    typecase = Type()
    with ExitStack() as stack:
        archive = stack.enter_context(ZipFile(s.W / IMAGES, "x", allowZip64=True))
        notes = c.rows(s.W / MANIFEST, layout(docs, typecase, archive))
    missing = "unsupported.json"
    files = {
        MANIFEST: notes,
        IMAGES: c.sha(s.W / IMAGES),
        missing: c.save(
            s.W / missing, dict(unknown=typecase.unknown, empty=typecase.empty)
        ),
    }
    totals = check(dict(files=files), docs)
    summary = {
        name: dict(unique=len(k), positions=sum(k.values()))
        for name, k in (
            ("input", typecase.symbols),
            ("unsupported", typecase.unknown),
            ("empty", typecase.empty),
        )
    }
    s.finish(
        "render", t, b, files=files, source=pin, pixels=SIZE, coverage=summary, **totals
    )
    print(totals, summary, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
