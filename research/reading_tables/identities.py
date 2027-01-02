"""Check every member of the original lesson stream while recovering anonymous shape identities."""

from collections import Counter
from random import Random
import sys

from . import study as s, lessons
from .study import c
from .selection import text
from equisymbol.reading_tables import identity, pattern
from equisymbol.studio_ink.typeset import literal

AMENDMENT = "a3d448bae8c7a2703fbdd6f059fc4d5eba2e0a17183c88853724cebf8ba408ae"


def restore(earlier, screen):
    data = s.lines("surfaces.jsonl.gz", earlier)
    marks = {}
    for ch, name, digest in data:
        if name == identity.GAP:
            glyph = literal(ch).reading.cells[0]
            assert c.digest(glyph.rgba) == digest
            marks[ch] = identity.key(glyph)
    display = str.maketrans({ch: name for ch, name, _ in data})
    rng = Random(lessons.SEED)
    wiki = s.lines("distinct-wiki.jsonl.gz", screen)
    contacts = s.lines("contacts.jsonl.gz", screen)
    original = [*lessons.wiki(wiki, rng), *lessons.directory(contacts, rng)]
    actual = original + list(lessons.variants(original, rng))
    old = c.consume(s.W / "lessons.jsonl.gz", earlier["files"]["lessons.jsonl.gz"])
    counts = Counter()
    for row, history in zip(actual, old, strict=True):
        req, grid = row["request"], row["grid"]
        output = dict(
            row,
            request=req.translate(display),
            grid=[[g.translate(display) for g in r] for r in grid],
        )
        assert output == history
        merged = text(grid) + req
        pictures = set(merged) & marks.keys()
        if pictures:
            counts["affected"] += 1
            local = identity.addresses(
                merged.translate(display), {marks[ch] for ch in pictures}
            )
            table = str.maketrans({ch: local[marks[ch]] for ch in pictures})
            row["grid"] = [[g.translate(table) for g in r] for r in grid]
            row["request"] = req.translate(table)
        if row["label"] is not None:
            y, x, _ = row["label"]
            if not pattern.clean(history["grid"][y][x]):
                counts["formerly_empty"] += 1
                counts[row["group"]] += 1
            assert pattern.clean(row["grid"][y][x])
    counts.update(
        rows=len(actual), distinct=len(set(marks.values())), symbols=len(marks)
    )
    return actual, counts


def main(pin):
    t, b, data = s.begin(
        "identities",
        [
            s.R / "identities.py",
            s.R / "lessons.py",
            s.R / "measure_shapes.py",
            s.E / "identity.py",
            s.E / "pattern.py",
            s.path("screen"),
            s.path("lock"),
            "tests/test_table_identity.py",
            c.check(s.A / "unnamed.md", AMENDMENT),
        ],
        "lessons",
        pin,
    )
    lock = s.read("lock", b[str(s.path("lock"))])
    assert lock["lessons"] == pin
    actual, counts = restore(data, s.read("screen", data["screen"]))
    assert counts["rows"] == data["rows"] and counts["formerly_empty"] == 41
    files = {"comparison.jsonl.gz": c.rows(s.W / "comparison.jsonl.gz", actual)}
    print(counts, flush=True)
    s.finish("identities", t, b, files, lessons=pin, counts=counts)


if __name__ == "__main__":
    main(*sys.argv[1:])
