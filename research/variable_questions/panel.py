"""Publish only counts and digests of the two external panels."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import os
import sys
from research.paragraph_arithmetic.panel import Images
from research.reading_confirmation import reserve
from research.two_questions.emit import printq
from . import data, study as s
from .study import c


def source(a, b, path):
    font = reserve.printer("zh", "serif")
    exercises = []
    refs = []
    with ZipFile(path / "pages.zip", "x") as bank:
        images = Images(bank)
        cache = {}

        def photo(line):
            if line not in cache:
                cache[line] = (
                    images.add(printq(font, line)) if font.supports(line) else None
                )
            return cache[line]

        def keep(origin, r, p, t, mate):
            identifier = origin + "-" + str(r["index"])
            row = dict(
                id=identifier,
                from_id=r["id"],
                i=len(exercises),
                group=r["group"],
                corpus=origin,
                page=photo(r["passage"]),
                prompt=photo(r["question"]),
                mate=mate,
                passage=r["passage"],
                question=r["question"],
            )
            exercises.append(row)
            refs.append(
                dict(i=row["i"], id=identifier, values=[x.value for x in p], label=t)
            )

        for i, (r, p, t) in enumerate(a):
            j = next(
                (
                    (i + z) % len(a)
                    for z in range(1, len(a))
                    if a[(i + z) % len(a)][0]["group"] != r["group"]
                ),
                None,
            )
            keep("math", r, p, t, j)
        for left, right in b:
            first = len(exercises)
            assert (
                left[0]["passage"] == right[0]["passage"]
                and left[-1][-1] != right[-1][-1]
            )
            keep("switch", *left, first + 1)
            keep("switch", *right, first)
    c.rows(path / "inputs.gz", exercises)
    c.rows(path / "labels.gz", refs)
    assert len({r["id"] for r in exercises}) == len(exercises)
    return dict(
        photos=len(images.stored),
        rows=len(exercises),
        missing=sum(x["page"] is None or x["prompt"] is None for x in exercises),
        face=c.sha(font.path),
    )


def main(plan):
    assert plan == s.PLAN
    tick, b = s.begin(
        "panel",
        "research/two_questions/emit.py",
        "research/reading_confirmation/reserve.py",
        "research/answer_transfer/printer.py",
        "research/paragraph_arithmetic/panel.py",
        reserve.printer("zh", "serif").path,
    )
    original = data.sources()
    history = data.old.files()
    exercises, pairs, report = data.pool()
    print(report, flush=True)
    counts = report["transfer"]
    ok = (
        counts["patterns"] >= 64 and min(counts["patterns_by_operation"].values()) >= 12
    )
    with TemporaryDirectory(dir=s.W) as tmp:
        folder = Path(tmp)
        details = source(exercises, pairs, folder)
        files = {p.name: c.sha(p) for p in folder.iterdir()}
        assert not any((s.W / k).exists() for k in files)
        for k in files:
            os.rename(folder / k, s.W / k)
    s.finish(
        "panel",
        tick,
        b,
        verified=True,
        sources=original,
        excluded_sources=history,
        coverage=report,
        qualification=ok,
        details=details,
        files=files,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
