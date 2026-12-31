"""Replay each visible insert, action and source position before reference access."""

import sys
from collections import Counter
from zipfile import ZipFile

from radial.stream_folio import Folio
from research.answer_bridge import freeze as prior

from . import emit
from . import study as s
from .emit import link
from .study import c


def splice(ink, k, result, question):
    if question is None:
        assert result["error"] == "camera"
        return
    received = ink.ink(k)
    wanted = Folio(
        received.cells + link.join.marks(" ").cells + ink.ink(question).cells
    )
    if result.get("error") == "insertion":
        assert len(wanted) > 256 or not len(received)
        return
    assert result["size"] == len(wanted) <= 256
    assert result["interval"] == [0, len(received)]
    ink.same(result["submitted"], wanted)
    if "prompt" in result:
        ink.same(result["prompt"], wanted)
    ink.count["splices"] += 1
    ink.count["transferred"] += len(received)


def subset(name, mode):
    return name + "_" + mode


def streams(panel):
    for name, rows, archive in emit.sources(panel):
        emit.inputs(rows)
        with ZipFile(archive) as photos:
            images = {k for r in rows for k in r["images"].values()}
            if name == "wiki":
                assert set(photos.namelist()) == images
            for key in images:
                assert c.digest(photos.read(key)) == key
        for mode in link.VIEWS if name == "wiki" else link.VIEWS[:1]:
            yield name, mode, rows


def audit(doc, panel, z):
    source = iter(s.rows(doc, link.LOG))
    ink = prior.Ink(z)
    counts = {}
    for name, mode, q in streams(panel):
        ledger = [next(source) for _ in q]
        before = Counter(ink.count)
        for i, (row, r) in enumerate(zip(ledger, q, strict=True)):
            assert (row["cohort"], row["view"], row["i"], row["id"]) == (
                name,
                mode,
                i,
                r["id"],
            )
            assert set(row["rows"]) == set(emit.ACTIONS)
            question = row["question"]
            if mode == "typed":
                ink.same(question, link.join.marks(r["whole"]))
            for op, records in row["rows"].items():
                assert set(records) == set(s.ARMS)
                if op in ("first", "bare", "direct"):
                    assert (
                        len(
                            {(a.get("page"), a.get("prompt")) for a in records.values()}
                        )
                        == 1
                    )
                for arm, item in records.items():
                    if op in ("via", "exchanged"):
                        donor = ledger[i if op == "via" else i ^ 1]["rows"]["first"][
                            arm
                        ]
                        k = prior.bridge(item, donor.get("event"))
                        if k:
                            splice(ink, k, item, question)
                    elif "prompt" in item:
                        assert item["prompt"] == question
                    else:
                        assert item["error"] == "camera"
                    ink.reading(dict(r, prompt=r["whole"]), item, op, mode, doc["cuts"])
            if not i % 48:
                print(name, mode, i, flush=True)
        total = len(q) * len(emit.ACTIONS) * len(s.ARMS)
        delta = ink.count - before
        assert (
            sum(delta[k] for k in ("ok", "camera", "no_bridge", "insertion")) == total
        )
        counts[subset(name, mode)] = dict(
            questions=len(q), total=total, counts=dict(delta)
        )
        ink.ink.cache_clear()
    assert next(source, None) is None
    return counts


def confirm(pin):
    doc = s.read("read", pin)
    assert doc["verified"]
    for k in doc["files"]:
        s.file(doc, k)
    return doc, s.read("population", doc["population"])


def main(pin):
    tick, b = s.begin(
        "freeze",
        s.path("read"),
        s.R / "freeze.py",
        s.R / "emit.py",
        "research/answer_address/seal.py",
        "research/paragraph_arithmetic/seal.py",
        "research/answer_bridge/freeze.py",
    )
    doc, panel = confirm(pin)
    with ZipFile(s.file(doc, link.INK)) as z:
        assert z.testzip() is None
        assert len(set(z.namelist())) == len(z.namelist()) == doc["stored"]
        checks = audit(doc, panel, z)
    s.finish(
        "freeze",
        tick,
        b,
        read=pin,
        files=doc["files"],
        weight=doc["weight"],
        population=doc["population"],
        checks=checks,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
