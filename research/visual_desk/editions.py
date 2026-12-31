"""Verify which part of each privately held PDF supplied the 96 labelled headings."""

import hashlib
import json
from pathlib import Path

import fitz

PRIVATE = Path(".local/stream-v1")
PUBLIC = Path("evidence/stream-v1")
HEAD = "evolution-2"
SEQUEL = "evolution-supplement"
# Physical PDF pages, one-based. The title/colophon pairs were inspected on the two scans.
IMPRINTS = {HEAD: [1, 3], SEQUEL: [1, 3, 519, 520]}
PAGES = "5b1ffd0544804acf872a98b0626029607f0839b9dedd3723105f2801405b87f5"
REVIEW = "251c4c94464fe90ea4a8193b1a5c5376a0a77781e50556b80bf5eaf55460444b"


def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def read(path, pin):
    assert sha(path) == pin
    return json.loads(path.read_bytes())


def inspect_files():
    assert __debug__
    base = PUBLIC / "book-history"
    work = PRIVATE / "book-history"
    originals = read(base / "pages.json", PAGES)
    marks = read(base / "review.json", REVIEW)
    inputs = read(work / "sources.json", originals["files"]["sources.json"])
    reviewed = read(work / "reviewed.json", marks["files"]["reviewed.json"])
    shelves = json.loads((PRIVATE / "reading-library/personal.json").read_bytes())[
        "sources"
    ]
    order = {t["png"]: t for t in inputs}
    assert len(order) == len(inputs) == 96
    verified = {}
    subjects = set()
    for key, pages in IMPRINTS.items():
        (path,) = [Path(p) for k, _, p in shelves if k == key]
        info = originals["editions"][key]
        assert sha(path) == info["pdf"]
        with fitz.open(path) as doc:
            assert len(doc) == info["pages"]
            # The same raster addresses remain private. Only fingerprints leave the directory.
            handles = {
                str(p): hashlib.sha256(doc[p - 1].get_pixmap().samples).hexdigest()
                for p in pages
            }
        cases = [
            r for r in reviewed if r["eligible"] and order[r["png"]]["book"] == key
        ]
        numbers = {order[r["png"]]["page"] for r in cases}
        chars = {r["head"] for r in cases}
        assert len(numbers) == len(chars) == len(cases) == 48
        assert min(numbers) > pages[-1] and max(numbers) <= info["pages"]
        assert not subjects.intersection(chars)
        subjects |= chars
        verified[key] = dict(
            pdf=info["pdf"],
            pages=info["pages"],
            numbering="one-based",
            imprint_pixels=handles,
            earliest=min(numbers),
            latest=max(numbers),
            eligible=len(chars),
        )
    return dict(
        sources=verified,
        subjects=len(subjects),
        source_manifest=PAGES,
        reviewed_manifest=REVIEW,
        pymupdf=fitz.VersionBind,
        code=sha(Path(__file__)),
    )


if __name__ == "__main__":
    result = inspect_files()
    print(json.dumps(result, indent=2, sort_keys=True))
