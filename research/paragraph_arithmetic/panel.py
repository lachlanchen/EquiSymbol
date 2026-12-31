"""Freeze source-only glyphs and real question order after both fits."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo
import os
import sys

from research.two_questions import emit as old
from research.reading_confirmation.reserve import printer

from . import study as s, course, occurrence
from .study import c

SIZE = 192
FONT = "8f2c103bfa3fd5de71f1b92b18f21906b5a26871fb7e19a9a4c9af539c3cc7ab"


def rank(key):
    return sha256(("number-page-v1/" + key).encode()).hexdigest()


def dependencies():
    return [
        s.R / "panel.py",
        *course.dependencies(),
        s.R / "occurrence.py",
        s.R / "learning.py",
        s.R / "train.py",
        "research/answer_transfer/printer.py",
        "research/two_questions/emit.py",
        "research/reading_confirmation/reserve.py",
        c.check(course.FONT, FONT),
    ]


class Images:
    def __init__(self, file):
        self.file = file
        self.stored = set()

    def add(self, raw):
        sha = sha256(raw).hexdigest()
        if sha not in self.stored:
            self.file.writestr(ZipInfo(sha), raw)
            self.stored.add(sha)
        return sha


def selection(records, size=SIZE):
    by = defaultdict(list)
    for i, t in enumerate(records):
        assert len(by[t["key"]]) == t["index"]
        by[t["key"]].append(i)
    keys = sorted(by, key=rank)[:size]
    assert len(keys) == size and size >= 2
    for j, key in enumerate(keys):
        alternate = keys[(j + 1) % size]
        assert key != alternate
        for index in by[key][:2]:
            yield index, by[alternate][0]


def render(rows, root):
    font = printer("en", "serif")
    address = {}
    selected = []
    failed = Counter()
    with ZipFile(root / "media.zip", "x") as archive:
        images = Images(archive)

        def make(value):
            if value not in address:
                address[value] = (
                    images.add(old.printq(font, value))
                    if font.supports(value)
                    else None
                )
            return address[value]

        for i, other in selection(rows):
            a, b = rows[i], rows[other]
            e = dict(
                i=i,
                id=a["id"],
                key=a["key"],
                displaced=other,
                page=make(a["passage"]),
                question=make(a["question"]),
                donor=make(b["passage"]),
            )
            for k in ("page", "question", "donor"):
                failed[k] += int(e[k] is None)
            selected.append(e)
    c.rows(root / "pictures.gz", selected)
    return dict(
        n=len(selected), groups=SIZE, skipped=dict(failed), images=len(images.stored)
    )


def confirm(pins):
    control = {}
    for name, pin in zip(s.ARMS, pins, strict=True):
        doc = s.read(name, pin)
        assert doc["verified"]
        assert doc["presentations"] == doc["plan"]["cases"] * course.EPOCHS
        assert doc["previous"] == list(pins[: len(control)])
        for k in doc["files"]:
            s.file(doc, k)
        control[name] = doc
    assert all(
        control["order"][k] == control["places"][k]
        for k in ("plan", "preflight", "course", "parameters", "initial")
    )
    return control


def main(*pins):
    clock, b = s.begin("panel", *dependencies(), *(s.path(k) for k in s.ARMS))
    assert __debug__
    states = confirm(pins)
    directory = s.W / "dev"
    assert not directory.exists()
    with TemporaryDirectory(dir=s.W) as work:
        root = Path(work) / "dev"
        root.mkdir()
        report = occurrence.prepare(root)
        assert report["coverage"]["retained"] == report["coverage"]["original"] == {}
        assert (
            report["compiled"]["questions"] == 9536 and report["compiled"]["sites"] == 0
        )
        rows = list(c.consume(root / "inputs.gz", report["source_rows"]))
        pictures = render(rows, root)
        assert len(rows) == 9536
        assert (
            report["numbers"]["projection"]
            == s.read("course", states["places"]["course"])["numbers"]["projection"]
        )
        os.rename(root, directory)
    files = {
        str(p.relative_to(s.W)): c.sha(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }
    size = sum((s.W / k).stat().st_size for k in files)
    s.finish(
        "panel",
        clock,
        b,
        files=files,
        size=size,
        verified=True,
        fits=dict(zip(s.ARMS, pins)),
        pictures=pictures,
        **report,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
