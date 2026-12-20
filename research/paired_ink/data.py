"""Freeze the printed training exercises separately from both pictured test panels."""

from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

from radial.stream_drawing import patch, strokes
from radial.stream_folio import Folio
from equisymbol.visual_dialogue import ink, caption_order as model
from research.scan_alphabet import capture as prior
from . import choose as d, lessons, questions, review

c = d.c
REGISTER = d.E / "method.md"
SEALED = d.E / "instructions.json"
DATA = d.W / "training.npz"
BANK = d.W / "lessons.jsonl.gz"
PANEL = d.W / "requests.jsonl.gz"
HEAD = c.M / "caption_order.py"


def make(tiles):
    @lru_cache(maxsize=10000)
    def render(t, face):
        if face == "legacy":
            return Folio.typed(t, tiles).cells[0].anonymous()
        if face not in ("sans", "serif"):
            raise ValueError("Unknown print face")
        return ink.letter(t, serif=(face == "serif"))

    def print_line(q):
        return Folio(tuple(render(t, q["face"]) for t in q["question"]))

    return print_line


def held():
    for old in (False, True):
        for i in range(64):
            for j, q in enumerate(questions.panel(i, old)):
                yield old, i, j, q


def source(pin):
    card = c.read(SEALED, pin)
    c.verify(card["bindings"])
    return card


def panel(card):
    return c.consume(PANEL, card["panel"]["private"])


def build(protocol, sources, inspection):
    t = c.start()
    if any(p.exists() for p in (DATA, BANK, PANEL, SEALED)):
        raise FileExistsError("Instructions already reserved")
    src = c.read(d.OUT, sources)
    checks = c.read(review.PUBLIC, inspection)
    assert checks["bindings"][str(d.OUT)] == sources and len(src["cases"]) == 64
    c.verify(src["bindings"])
    c.verify(checks["bindings"])
    bindings = {
        str(REGISTER): protocol,
        str(d.OUT): sources,
        str(review.PUBLIC): inspection,
        str(d.prior_pages.OUT): d.PREVIOUS,
        **c.pins(
            [
                *c.BASE_SOURCE,
                HEAD,
                prior.d.R / "choose.py",
                prior.d.R / "capture.py",
                d.R / "lessons.py",
                d.R / "questions.py",
                d.R / "data.py",
                "radial/stream_drawing.py",
                "research/stream_whole_questions.py",
                Path("models/glyph-stream/tiles/manifest.json"),
            ]
        ),
        **c.pins(ink.FONT_HOME / n for n, _ in ink.FACES),
    }
    c.verify(bindings)
    tiles = prior.palette()
    draw = make(tiles)
    assert model.LOC == lessons.LOC and model.UNITS == lessons.FORMS
    # Only images and task codes are retained in the optimization arrays.
    unique = {}
    patches = []

    def index(g):
        if g not in unique:
            unique[g] = len(patches)
            patches.append(patch(g.original()))
        return unique[g]

    rows = list(lessons.lessons())
    text = {lessons.fold(q["question"]) for q in rows}
    assert len(rows) == len(text) == lessons.COUNT
    span = max(len(x["question"]) for x in rows)
    lengths = np.empty(len(rows), "i4")
    y = np.empty((len(rows), 3), "i4")
    ix = np.zeros((len(rows), span), "i4")
    for i, q in enumerate(rows):
        printed = draw(q)
        lengths[i] = len(printed)
        ix[i, : len(printed)] = [index(g) for g in printed.cells]
        y[i] = (
            model.LOC.index(q["location"]),
            model.UNITS.index(q["units"]),
            int(q["reverse"]),
        )
        if i % 512 == 0:
            assert np.array_equal(
                np.array(patches)[ix[i, : len(printed)]], strokes(printed).numpy()
            )
    assert 1 <= min(lengths) <= max(lengths) <= model.LIMIT
    table = np.stack(patches)
    assert np.isfinite(table).all()
    incoming = []
    normalized = set()
    tally = Counter()
    for old, i, j, q in held():
        printed = draw(q)
        assert 0 < len(printed) <= model.LIMIT
        short = lessons.fold(q["question"])
        assert short not in text
        normalized.add(short)
        if q["face"] == "legacy":
            assert printed == Folio.typed(q["question"], tiles).strip_labels()
        else:
            assert printed == ink.typeset(q["question"], serif=q["face"] == "serif")
        assert q["prompt"] == c.digest(q["question"])
        incoming.append(dict(prior=old, page=i, request=j, ink=printed.fingerprint))
        tally["prior" if old else q["kind"]] += 1
    assert len(incoming) == 64 * (30 + 8)
    c.verify(bindings)
    data = c.install(
        DATA,
        lambda f: np.savez_compressed(
            f, indices=ix, bank=table, lengths=lengths, targets=y
        ),
    )
    reference = c.rows(BANK, rows)
    request = c.rows(PANEL, incoming)
    stats = dict(
        bindings=bindings,
        exercises=dict(
            private=reference,
            n=len(rows),
            distinct=len(text),
            data=data,
            bytes=DATA.stat().st_size,
            cells=len(table),
            visits=int(lengths.sum()),
            width=span,
            faces=Counter(q["face"] for q in rows),
            languages=Counter(q["language"] for q in rows),
            orders=np.bincount(y[:, 1]).tolist(),
            reverse=int(y[:, 2].sum()),
            scope=np.bincount(y[:, 0]).tolist(),
            outside_legacy_table=sorted(
                {
                    ch
                    for q in rows
                    if q["face"] == "legacy"
                    for ch in q["question"]
                    if ch not in tiles.table
                }
            ),
        ),
        panel=dict(
            n=len(incoming),
            private=request,
            distinct=len(normalized),
            counts=tally,
            overlap=len(normalized & text),
        ),
        cost=c.cost(t),
    )
    print(
        "instructions",
        c.save(SEALED, stats),
        stats["exercises"],
        stats["panel"],
        stats["cost"],
    )


if __name__ == "__main__":
    build(*sys.argv[1:])
