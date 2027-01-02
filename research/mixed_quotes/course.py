"""Canonical training questions with either a regular or a direct-ink decision."""

from collections import Counter
from dataclasses import asdict
import sys
from PIL import Image
from radial.stream_folio import Folio, Glyph
from equisymbol.paired_stream import PairedStrip
from equisymbol.visual_dialogue import ink_slots
from equisymbol.letter_parts import camera, marks
from equisymbol.studio_ink.typeset import literal
from equisymbol.open_quote.pages import Book
from equisymbol.marked_paragraphs.sight import Request, Outside
from equisymbol.mixed_quotes.script import features
from research.answer_runs import course as structure
from research.ink_in_context import press, compose, study as paper
from research.marked_paragraphs import study as existing
from . import study as s, print_pages
from .learn import Fit
from .study import c

CODE = [
    *print_pages.CODE,
    s.R / "course.py",
    existing.E / "sight.py",
    existing.E / "page.py",
    "equisymbol/paired_stream.py",
    "equisymbol/open_quote/pages.py",
    "equisymbol/letter_parts/marks.py",
    "equisymbol/studio_ink/typeset.py",
    "equisymbol/visual_dialogue/ink_slots.py",
    "equisymbol/letter_parts/camera.py",
    "research/answer_runs/course.py",
    ink_slots.DEFAULT / "detector.json",
    ink_slots.DEFAULT / "lines.safetensors",
]
EXAMPLES = "teaching.gz"
EYE = "script.npz"


def placement(key):
    return int(c.digest(f"{s.SEED}/{key}")[:8], 16) % 2


def interleave(full, spans, tiles, omit):
    assert len(spans) == len(tiles)
    pieces = []
    cuts = []
    placed = {}
    start = 0
    for i, ((lo, h), tile) in enumerate(zip(spans, tiles, strict=True)):
        assert start <= lo < h <= len(full)
        if i == omit:
            continue
        pieces.append(full[start:lo])
        placed[i] = lo - sum(
            b - a - 1 for j, (a, b) in enumerate(spans[:i]) if j != omit
        )
        pieces.append(" ")
        cuts.append(placed[i])
        start = h
    pieces.append(full[start:])
    cells = list(literal("".join(pieces)).reading.cells)
    for i, site in placed.items():
        cells[site] = tiles[i]
    surface = Folio(tuple(cells))
    return PairedStrip(surface, surface), cuts, placed


def examples():
    train = compose.serving(s.MATERIAL, "teaching")
    entries = compose.course(paper.original("follow-ink/sources"), "training")
    assert len(train) == len(entries) == 3472
    with compose.archive(s.MATERIAL, "course.zip") as z:
        for earlier in train:
            doc = entries[earlier["ordinal"]]
            assert doc["key"] == earlier["key"] and doc["lang"] == earlier["lang"]
            assert [r["ask"] for r in doc["questions"]] == earlier["asks"]
            assert [earlier["spans"][a] for a in earlier["answers"]] == [
                q["sites"][0] for q in doc["questions"]
            ]
            raw = compose.get(z, earlier["image"])
            pixels = compose.ink(raw)
            tiles = []
            for loc in earlier["locations"]:
                grid = press.chip(pixels, loc["rect"])
                assert press.signature(grid) == loc["key"]
                tiles.append(Glyph.from_image(Image.fromarray(255 - grid)))
            yield earlier, doc, camera.picture(raw), tiles


def teacher(book, known, doc, tiles, check=False):
    role = placement(doc["key"])
    answer, keep = known["answers"][role], known["answers"][1 - role]
    page, positions, mapping = interleave(doc["page"], known["spans"], tiles, keep)
    assert len(positions) == len(tiles) - 1
    targets = [0, 0]
    targets[role] = positions.index(mapping[answer]) + 1
    queries = []
    for ask in known["asks"]:
        q = literal(ask)
        sample = Request.from_packet(book, page, q, positions)
        if check:
            assert PairedStrip.loads(page.eqr) == page
            sample.verify(book, page, q, positions)
        queries.append(asdict(sample))
    return dict(
        key=c.digest(doc["key"]),
        lang=known["lang"],
        n=known["ordinal"],
        positions=positions,
        targets=targets,
        queries=queries,
    )


def main(pin):
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    clock, b = s.begin("teach", *CODE, c.check(s.path("print"), pin))
    assert s.read("print", pin)["images"] == 676
    book = Book(marks.extend(structure.tapes()))
    training = []
    cues = []
    labels = []
    reasons = Counter()
    languages = Counter()
    pointer = Counter()
    for i, (old, doc, image, tiles) in enumerate(examples()):
        cues.append(features(image)[None, :])
        labels.append(int(old["lang"] == "zh"))
        try:
            example = teacher(book, old, doc, tiles, len(training) % 250 == 0)
        except Outside as e:
            reasons[str(e)] += 1
            continue
        training.append(example)
        pointer[str(placement(old["key"]))] += 1
        languages[old["lang"]] += 1
        if i % 200 == 0:
            print(i, len(training), flush=True)
    assert (
        len(training) >= 1600
        and len(training) + sum(reasons.values()) == len(labels) == 3472
    )
    fit, script = Fit(cues, labels, 0.001, 0.001).fit()
    correct = sum(
        int((fit.raw(x)[0] > 0) == y) for x, y in zip(cues, labels, strict=True)
    )
    files = {
        EYE: c.install(s.W / EYE, fit.save),
        EXAMPLES: c.rows(s.W / EXAMPLES, training),
    }
    s.finish(
        "teach",
        clock,
        b,
        source=pin,
        script=script,
        fit_correct=correct,
        files=files,
        signed=pointer,
        articles=len(training),
        languages=languages,
        omitted=reasons,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
