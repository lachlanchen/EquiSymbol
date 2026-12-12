"""Process all page pixels once before any joint optical grading."""

import argparse
from dataclasses import asdict
import time

from radial.stream_agreement import Agreement
from radial.stream_folio import Folio
from radial.stream_caption import cluster
from radial.stream_column import Column
from research.stream_agreement_sources import D, P, enrolled, acquire, read, sha, write
from research.review_stream_agreement import SUPPLIED
from research.train_stream_column import WEIGHTS, validated_fit, expense
from research.train_stream_routing import SUBJECT
from research.train_stream_agreement import FIT, MODEL, verify, SETTINGS
from research.read_stream_caption import DEC, SEALED, sample, inputs, start, CONFIG, PrintLabels

REG = "1167bba6886771a60dacdb9d547ff19a52bba0a597db411dddb32c093a4efc7c"
PARTS = ("test", "new", "further")
ANSWERS = D / "predictions.json"
FREEZE = P / "freeze.json"


def provenance(pin):
    card = verify(pin)
    if sha(SEALED) != REG or read(SEALED)["decisions"] != sha(DEC):
        raise ValueError("Wrong open reading history")
    return card, {str(p): sha(p) for p in (SEALED, MODEL, FIT, "research/emit_stream_agreement.py")}


def rows(part):
    if part not in PARTS:
        raise ValueError("Not a caption evaluation")
    if part == "further":
        return enrolled(SUPPLIED)
    chosen = {r["id"] for r in read(DEC)[part]}
    return [r for r in inputs(part) if r["id"] in chosen]


def decision(q):
    r = q.print
    return dict(
        index=r.index,
        evidence=sample(r.strip) if r.strip else None,
        letters=[sample(g) for g in r.letters.cells],
        old=r.whole.label,
        combined=r.label,
        open=r.open,
        final=q.label,
        route=q.route,
        probability=q.probability,
        stable=q.stable,
    )


def run(pin):
    if FREEZE.exists() or ANSWERS.exists():
        raise FileExistsError(FREEZE)
    t, c = time.perf_counter(), time.process_time()
    card, binds = provenance(pin)
    original, net, plates = start()
    reader = PrintLabels.load(original, net, CONFIG, SETTINGS)
    verifier = Agreement.load(reader, MODEL, card["model"])
    col = Column.load(original, WEIGHTS, validated_fit(SUBJECT)["model"])
    assert col.line is reader.eye.net
    prior = read(DEC)
    outputs = {}
    for part in PARTS:
        recs = []
        for j, s in enumerate(rows(part)):
            image = acquire(s)
            page = plates.read(image)
            usable = page.active
            indices = cluster(page.items) if usable else ()
            count = len(indices)
            details = []
            if count:
                result = col(page.cells.take(indices))
                begin = time.perf_counter()
                details = list(map(decision, verifier(page)))
                elapsed = time.perf_counter() - begin
            else:
                result = ()
                elapsed = 0.0
            assert [q["index"] for q in details] == list(indices)
            cells = page.cells if usable else Folio(())
            if cells:
                check = Folio.join(list(cells.pages()))
                assert check.fingerprint == cells.fingerprint and not any(c.text for c in check.cells)
            row = dict(
                id=s["id"],
                png=s["png"],
                items=[asdict(z) for z in page.items] if usable else [],
                vote=asdict(page.vote),
                stream=[sample(g) for g in cells.cells],
                names=[asdict(z) for z in result],
                replies=details,
                seconds=elapsed,
            )
            if part in prior:
                orig = prior[part][j]
                assert orig["id"] == s["id"] and orig["png"] == s["png"]
                for rec, k in zip(orig["replies"], details, strict=True):
                    assert rec["index"] == k["index"] and rec["whole"]["label"] == k["old"]
                    assert rec["open"] == k["open"] and rec["label"] == k["combined"]
                    assert [v["digest"] for v in rec["letters"]] == [v["digest"] for v in k["letters"]]
            recs.append(row)
        outputs[part] = recs
        print(part, len(recs), round(time.perf_counter() - t, 3))
    write(ANSWERS, outputs)
    write(
        FREEZE,
        dict(
            bindings=binds,
            fit=pin,
            answers=sha(ANSWERS),
            sizes={k: len(rows) for k, rows in outputs.items()},
            cost=expense(t, c),
        ),
    )
    print("sealed", sha(FREEZE))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pin")
    run(p.parse_args().pin)
