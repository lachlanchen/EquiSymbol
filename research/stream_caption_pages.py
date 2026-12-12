"""Record the caption readings separately from the automatic book inputs."""

from collections import Counter
from pathlib import Path

from research.stream_plate_sources import BOOKS, PRIVATE, PUBLIC, sha, read, write
from research.review_stream_plates import marked_sources
from research.train_stream_plates import GOLD
from research.stream_book_routing import roster, acquire
from research.review_stream_routing import truth
from research.train_stream_routing import SOURCE, ANNOTATIONS

OUT = PUBLIC / "stages"
LOCAL = PRIVATE / "stages"
MANIFEST = OUT / "references.json"
STUDY = OUT / "design.md"
PARTS = ("fit", "dev", "test", "new")
ROUTE = "49c585c169e3fc45a82e5f861cfe9c2f648e2dce33e8436e79879b9529c27012"


def inputs(part):
    if part not in PARTS:
        raise ValueError("Unknown study")
    for r in roster(part, SOURCE):
        if r["book"] in BOOKS:
            yield r


def pins():
    if sha(PUBLIC / "routing" / "result.json") != ROUTE:
        raise ValueError("Changed base model study")
    return {
        str(f): sha(f)
        for f in (
            STUDY,
            Path("research/stream_caption_pages.py"),
            PUBLIC / "routing" / "result.json",
            PUBLIC / "routing" / "references.json",
            PUBLIC / "routing" / "sources.json",
        )
    }


def annotated(part):
    if part == "new":
        marks, _ = truth(SOURCE, ANNOTATIONS)
    else:
        marks = {r["id"]: b for r, b in marked_sources(part, GOLD)}
    pages = [r for r in inputs(part) if r["book"] in BOOKS[:2]]
    reading = read(LOCAL / (part + ".json"))
    assert list(reading) == [r["id"] for r in pages]
    for r in pages:
        desc = reading[r["id"]]
        assert desc["png"] == r["png"]
        shapes = sorted(marks[r["id"]], key=lambda x: sum(x["box"][1::2]))
        assert all(b["kind"] == "column" for b in shapes)
        yield r, [(b["box"], cap) for b, cap in zip(shapes, desc["captions"], strict=True)]


def labeled(part, seal):
    if not seal or sha(MANIFEST) != seal:
        raise ValueError("Missing caption seal")
    rec = read(MANIFEST)
    if pins() != rec["bindings"] or sha(LOCAL / (part + ".json")) != rec["references"][part]["file"]:
        raise ValueError("Changed study or readings")
    yield from annotated(part)


def reserve():
    if MANIFEST.exists():
        raise FileExistsError("Do not replace previous visual references")
    reports = {}
    names = set()
    for part, n in zip(PARTS, (67, 16, 24, 31), strict=True):
        cases = list(annotated(part))
        assert len(cases) == n
        labels = Counter()
        for r, labs in cases:
            assert r["id"] not in names
            names.add(r["id"])
            w, h = acquire(r).size
            for (x, y, a, b), s in labs:
                assert isinstance(s, str) and s and 0 <= x < a <= w and 0 <= y < b <= h
                labels[s] += 1
        reports[part] = dict(
            file=sha(LOCAL / (part + ".json")),
            pages=n,
            marks=sum(labels.values()),
            labels=labels,
            other_pages=sum(r["book"] in BOOKS[2:] for r in inputs(part)),
        )
    write(
        MANIFEST,
        dict(
            bindings=pins(),
            references=reports,
            notes=[
                "Model visual annotation of individual right-hand captions on the complete original columns before fitting.",
                "Inspected every label at reduced scale and the exceptional ones at scan scale. Not an independent human transcription.",
                "One damaged training label has an uncertain middle character. Preserve the crop and train its label as unknown.",
                "Publication retains only per-caption counts and file digests. Ordering for the private ledger is by form center.",
            ],
        ),
    )
    print(sha(MANIFEST))


if __name__ == "__main__":
    reserve()
