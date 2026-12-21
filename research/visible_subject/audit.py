"""Recheck every proposal and receipt from original pixels before reference access."""

from collections import Counter
import sys
from zipfile import ZipFile

import torch
from equisymbol.visual_dialogue import ink, visible_subject as v
from research.pictured_catalogue.audit import HeapReader, VerifyInk, same
from research.pictured_catalogue.emit import unpack
from . import emit, study as s
from .study import c


def files(record):
    if set(record["files"]) != set(emit.FILES):
        raise ValueError("Incomplete release")
    return [c.check(s.ARCHIVE / key, record["files"][key]) for key in emit.FILES]


def logs(row, fd):
    data = dict(name={}, order={})
    for event in row["calls"]:
        h = tuple(event["history"])
        layer = data[event["kind"]]
        assert h not in layer
        layer[h] = unpack(fd, event)
    assert list(data["order"]) == [(j,) for j in range(4)]
    assert len(data["name"]) == row["clocks"]["distinct_title_calls"]
    return data["name"], list(data["order"].values())


def decision(record):
    data = dict(record)
    data["visited"] = tuple(tuple(h) for h in data["visited"])
    if data["witness"] is not None:
        data["witness"] = tuple(data["witness"])
    for key in ("lower", "rival", "denominator", "remaining"):
        data[key] = int(data[key])
    return v.m.catalogue_law.Decision(**data)


def recover(image, row, fd, readers, detectors, codes):
    history, order = logs(row, fd)
    used = set()
    decisions = {}
    for key, heap in readers.items():
        record = row["candidates"][key]
        heap.verify(record, history)
        d = decision(record)
        used.update(d.visited)
        decisions[key] = d
    assert used == set(history)
    named = decisions["open"]
    check = None
    if named.certified:
        assert v.m.visual_title(named)
        check = v.verify_name.evidence(image, named.name)
    points = {k: model.read(image) for k, model in detectors.items()}
    replies = v.choices(decisions, points, check)
    direction = v.m.decision(order, codes)
    same(direction, row["direction"])
    raw = sum(
        float(x[codes[j % 2]]) - float(x[codes[1 - j % 2]]) for j, x in enumerate(order)
    )
    assert raw == direction["mean"] * 4 and (raw < 0) == direction["reverse"]
    return v.Reading(replies, decisions, points, check, direction, {})


@torch.inference_mode()
def main(pin):
    t = s.begin("verified")
    output, bound = s.load("answers", pin)
    bound.update(c.pins([s.R / "audit.py", "research/pictured_catalogue/audit.py"]))
    model, _ = s.load("fit", output["fit"])
    enrollment, _ = s.load("sources", output["source"])
    cases, questions = s.inputs(enrollment)
    answers, logits, drawings = files(output)
    rows = c.consume(answers, output["files"][answers.name])
    detectors = emit.detectors(model)
    caption = v.chronology.restore()
    counts = Counter()
    with ZipFile(questions) as z, ZipFile(drawings) as archive, logits.open(
        "rb"
    ) as fd, v.volume.library() as book:
        confirm = VerifyInk(archive)
        verify = dict(
            open=HeapReader(v.m.index(detectors["joint"].alphabet.names)),
            closed=HeapReader(v.m.index(v.m.titles(book))),
        )
        for i, (q, row) in enumerate(zip(cases, rows, strict=True), 1):
            raw = z.read(q["png"] + ".png")
            image = ink.photo(raw)
            assert (
                c.digest(raw) == q["png"]
                and ink.visual_hash(image) == q["rgb"]
                and all(row[k] == a for k, a in q.items())
            )
            r = recover(image, row, fd, verify, detectors, output["read"]["labels"])
            replay = emit.evidence(r, confirm.put) | emit.replies(
                book, caption, r, confirm.put
            )
            same(replay, {k: row[k] for k in replay})
            counts.update(
                cases=1,
                choices=len(r.decisions),
                certificates=len(r.candidates),
                logits=len(row["calls"]),
                fixation_maps=len(r.points),
                proposed_pages=len(row["pages"]),
            )
            if i % 64 == 0:
                print("verified", i, round(c.cost(t)["wall_s"], 1), flush=True)
        assert not fd.read(1)
        confirm.verify(output["generation"]["unique_packets"])
    assert counts["cases"] == output["total"] == enrollment["questions"]
    s.publish(
        "verified",
        t,
        bound,
        answers=pin,
        checked=dict(counts),
        packets=len(confirm.seen),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
