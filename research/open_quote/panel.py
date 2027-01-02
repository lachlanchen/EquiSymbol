"""Open only the photographed questions and pages. The two cohorts have different permanent tables."""

from collections import Counter
from zipfile import ZipFile
import sys

from equisymbol.open_quote.pages import Book, register, split
from equisymbol.full_script import alphabet
from equisymbol.paired_stream import PairedStrip
from research.answer_runs import study as original, camera, course as first
from research.letter_parts import study as latin, capture, replies
from . import study as s
from .study import c

CAMERA = "85d01b749e8b9f3eae1a1cd06e6955c2f4dd17e68044c6196300b686edca7cb3"
PANELS = ("earlier", "letters")
INPUTS = "panel.jsonl.gz"


def source(tag, pin):
    if tag == "earlier":
        if pin != CAMERA:
            raise ValueError("Original camera required")
        doc = original.read("camera", pin)
        for r in original.rows(doc, camera.SOURCES):
            yield dict(
                panel=tag,
                index=r["index"],
                area=r["case"]["part"],
                p=r["page"],
                q=r["question"],
            )
    elif tag == "letters":
        doc = latin.read("capture", pin)
        i = 0
        for r in replies.schedule(latin.rows(doc, capture.READINGS)):
            if r["mode"] != "parts":
                continue
            yield dict(
                panel=tag,
                index=i,
                area=r["lang"],
                p=r["p"],
                q=r["q"],
                rank=r["rank"],
                face=r["face"],
            )
            i += 1
    else:
        raise ValueError("Unknown comparison")


def library(tag, pin):
    if tag == "earlier":
        return ZipFile(original.file(original.read("camera", pin), camera.INK))
    if tag == "letters":
        return ZipFile(latin.file(latin.read("capture", pin), capture.PACKETS))
    raise ValueError("Unknown source")


def get(z, key):
    if key is None:
        return None
    raw = z.read(key + ".eqr")
    if c.digest(raw) != key:
        raise ValueError("The original ink has changed")
    return raw


def describe(book, page, question):
    if not page or not question:
        return dict(missing="input", active=0)
    base = book.base
    prior = base.inspect(page, question)
    raw, p, q, excess = register(base, page, question)
    new = book.open(page, question)
    physical = new.inspect(page, question)
    assert (physical.page, physical.question) == (p, q)
    assert new.physical == raw and physical.line == book.line(p, q)
    # The frozen tape has anonymous cells in exactly the affected fields.
    assert bool(raw) == any(prior.blocked().values())
    for left, right in ((prior.page, p), (prior.question, q)):
        assert left == tuple(k if k < book.first else 1 for k in right)
    assert len(p) == len(PairedStrip.loads(page)) and len(q) == len(
        PairedStrip.loads(question)
    )
    return dict(
        missing=None if physical.within else "width",
        active=len(raw),
        overflow=excess,
        symbols=sum(k >= book.first for k in p + q),
        local_p=sum(k >= book.first for k in p),
        local_q=sum(k >= book.first for k in q),
        barriers=prior.blocked(),
        fixed=len(prior.line),
        available=prior.within,
        positions=len(physical.line),
        groups=[len(split(base, p)), len(split(base, q))],
    )


def main(earlier, letters, fit):
    t, b = s.begin(
        "panel",
        s.R / "panel.py",
        c.check(s.path("free"), fit),
        c.check(original.path("camera"), earlier),
        c.check(latin.path("capture"), letters),
        original.R / "camera.py",
        latin.R / "replies.py",
        latin.R / "capture.py",
        "equisymbol/full_script/alphabet.py",
        "equisymbol/paired_stream.py",
    )
    free = s.read("free", fit)
    shared = s.read("shared", free["previous"])
    assert shared["course"] == free["course"] and free["initial"] == shared["initial"]
    assert (
        free["body"] == shared["body"]
        and free["train"]["targets"] == shared["train"]["targets"]
    )
    standard = first.tapes()
    tables = [standard, alphabet.expand(standard)]
    records = []
    counts = {}
    for j, (tag, pin) in enumerate(zip(PANELS, (earlier, letters), strict=True)):
        book = Book(tables[j])
        count = Counter()
        with library(tag, pin) as z:
            for i, row in enumerate(source(tag, pin)):
                assert i == row["index"]
                state = describe(book, get(z, row["p"]), get(z, row["q"]))
                if i % 250 == 0:
                    print(tag, i, flush=True)
                count.update(
                    rows=1,
                    empty=state["missing"] == "input",
                    long=state["missing"] == "width",
                    unseen=int(state["active"] > 0),
                    types=state["active"],
                    overflow=state.get("overflow", 0),
                    symbols=state.get("symbols", 0),
                    fixed_long=int(not state.get("available", True)),
                )
                records.append(dict(**row, **state))
        counts[tag] = count
    assert (
        counts["earlier"]["rows"] == 1910
        and counts["earlier"]["unseen"] == 367
        and counts["letters"]["rows"] == 768
    )
    files = {INPUTS: c.rows(s.W / INPUTS, records)}
    print(counts, flush=True)
    s.finish(
        "panel",
        t,
        b,
        files=files,
        counts=counts,
        receipts=dict(earlier=earlier, letters=letters),
        rows=len(records),
        free=fit,
        shared=free["previous"],
        body=free["body"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
