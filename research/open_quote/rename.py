"""Replace unknown forms by distinct drawings and replay the recorded minibatches."""

from collections import Counter
from zipfile import ZipFile
import sys

from radial.stream_folio import Folio, Glyph
from equisymbol.ink_translation.addresses import pixels
from equisymbol.open_quote.pages import Book
from equisymbol.open_quote.pen import Pen
from equisymbol.paired_stream import PairedStrip
from research.answer_runs import study as original
from research.letter_parts.replies import alphabet_pair
from . import panel, training, study as s, emit
from .study import c
import torch

CHANGES = "replacements.jsonl.gz"


def drawings(shapes, known=()):
    """One 13 by 9 badge per identity. Use the seven bits of the local index."""
    out = {}
    for i, g in enumerate(shapes):
        if i >= 128:
            raise ValueError("Too many new forms")
        bits = [(i >> k) & 1 for k in range(7)]
        rgba = bytes(
            v
            for y in range(9)
            for x in range(13)
            for v in (
                (13, 29, 47, 255)
                if (
                    x in (0, 12)
                    or y in (0, 8)
                    or (3 <= x <= 9 and (y == (3 if bits[x - 3] else 5)))
                )
                else (251, 247, 243, 255)
            )
        )
        out[pixels(g)] = Glyph(13, 9, rgba)
    new = {pixels(g) for g in out.values()}
    if len(new) != len(shapes) or new.intersection(out) or any(k in known for k in new):
        raise ValueError("Renaming must be into unused, distinct signs")
    return out


def change(raw, mapping):
    """Both planes show the new drawing wherever the proposed unknown recurs."""
    v = PairedStrip.loads(raw)
    refs = [mapping.get(pixels(g)) for g in v.reading.cells]

    def repaint(f):
        return Folio(
            tuple(a if a is not None else b for a, b in zip(refs, f.cells, strict=True))
        )

    return PairedStrip(repaint(v.original), repaint(v.reading)).eqr


def replace(site, question, known):
    lookup = drawings(site.tape.physical, known)
    left = change(site.source, lookup)
    right = change(question, lookup)
    frame = emit.decoder.Frames.see(site.tape.book.open(left, right), left, right)
    assert site.example.line == frame.example.line
    assert (
        site.example.page == frame.example.page
        and site.example.question == frame.example.question
    )
    assert tuple(lookup.values()) == frame.tape.physical
    return frame, lookup, dict(p=c.digest(left), q=c.digest(right))


def compare(previous, now, archive, mapping):
    assert set(previous) == set(now)
    raw = {}
    for k, v in previous.items():
        if k in ("packet", "quote"):
            before = panel.get(archive, v)
            expected = change(before, mapping)
            assert v != c.digest(expected)
            assert PairedStrip.loads(expected) == PairedStrip.loads(now[k])
            assert expected == now[k]
            raw[k] = c.digest(expected)
        else:
            assert now[k] == v, k
    assert now["register"]["returned"] > 0
    return raw


@torch.no_grad()
def main(pin):
    t, b = s.begin(
        "rename",
        *emit.CODE,
        s.R / "rename.py",
        "research/letter_parts/replies.py",
        "equisymbol/letter_parts/marks.py",
        "tests/test_open_renaming.py",
        c.check(s.path("responses"), pin),
        gpu=True,
    )
    doc = s.read("responses", pin)
    inputs = s.read("panel", doc["panel"])
    records = list(s.rows(doc, emit.BOOK))
    assert len(records) == doc["total"]
    tape, wide, _ = alphabet_pair()
    meter = original.earlier.energy.energy()
    net = training.attach(tape)
    assert training.frozen(net) == doc["body"]
    table = emit.build(net, tape, inputs, "shared")
    assert training.frames(table) == doc["weights"]["shared"]
    summaries = {}
    log = []
    with ZipFile(s.file(doc, emit.ZIP)) as archive:
        for tag in panel.PANELS:
            base, body = emit.models(tape, net, tag)
            book = Book(base)
            writer = Pen(book, body, table)
            rows = emit.bind(records, tag)
            pool = [
                i
                for i, r in enumerate(rows)
                if "shared" in r["arms"] and r["arms"]["shared"]["register"]["returned"]
            ]
            assert len(pool) == doc["comparisons"][tag]["arms"]["shared"].get(
                "quotes_local", 0
            )
            chosen = set(pool[:32])
            counts = Counter(available=len(pool), selected=len(chosen))
            with panel.library(tag, inputs["receipts"][tag]) as z:
                for j, g in enumerate(emit.batches(rows)):
                    if not chosen.intersection(g):
                        continue
                    sites = emit.frames(rows, z, g, book)
                    changed = {}
                    for at, i in enumerate(g):
                        if i in chosen:
                            sites[at], keys, info = replace(
                                sites[at], panel.get(z, rows[i]["q"]), wide.ink.inverse
                            )
                            changed[i] = (keys, info)
                    result = writer.batch(sites)
                    counts.update(batches=1, replayed=len(g))
                    for i, v in zip(g, result, strict=True):
                        old = rows[i]["arms"]["shared"]
                        if i in chosen:
                            keys, info = changed[i]
                            info.update(compare(old, v, archive, keys))
                            counts.update(
                                identical=1,
                                marks=v["glyphs"],
                                drawings=len(keys),
                                returned=v["register"]["returned"],
                                actions=len(v["decisions"]),
                            )
                            log.append(dict(panel=tag, index=i, batch=j, **info))
                        else:
                            assert all(
                                (
                                    c.digest(v[k])
                                    if k in ("packet", "quote") and v[k] is not None
                                    else v[k]
                                )
                                == x
                                for k, x in old.items()
                            )
                    if j % 6 == 0:
                        print(tag, counts, flush=True)
            assert counts["identical"] == counts["selected"]
            print(tag, counts, flush=True)
            summaries[tag] = counts
    assert training.frozen(net) == doc["body"]
    files = {CHANGES: c.rows(s.W / CHANGES, log)}
    s.finish("rename", t, b, board=meter, responses=pin, files=files, checks=summaries)


if __name__ == "__main__":
    main(*sys.argv[1:])
