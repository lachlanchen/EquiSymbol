"""Authenticate transported glyphs and all address choices before loading targets."""

from __future__ import annotations
from collections import Counter
from math import isclose
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import torch

from equisymbol.visual_dialogue import visual_order as model, subject, fovea
from . import produce as run
from .produce import (
    c,
    d,
    v,
    compare,
    ledger,
    records,
    fit,
    ink,
    library,
    Carrier,
    lexicon,
)


def same(a, b):
    if c.orjson.dumps(a, option=c.orjson.OPT_SORT_KEYS) != c.orjson.dumps(
        b, option=c.orjson.OPT_SORT_KEYS
    ):
        raise ValueError("Expected decision differs from the archived reply")


def sheet(table, info, blind, reference):
    image, boxes = table.render(labels=not blind)
    assert reference == ink.visual_hash(image)
    rows = model.labels(image, boxes)
    hashes = tuple(c.digest(b.tobytes()) for b in rows)
    assert tuple(info["labels"]) == hashes
    orig = tuple(model.Glyph.from_image(image.crop(rect)).digest for rect in boxes)
    assert tuple(info["originals"]) == orig == tuple(r.ink.digest for r in table.rows)
    return model.Sheet(hashes, orig, tuple(map(tuple, info["values"])))


def issued(table, reply, reverse, archive, inputs=None):
    wanted = reply.order(reverse, inputs)
    assert (
        len(wanted) == len(inputs)
        if inputs is not None
        else len(wanted) == sum(b > 0 for b, _ in reply.values)
    )
    remaining = (
        list(inputs)
        if inputs is not None
        else [i + 1 for i, (b, _) in enumerate(reply.values) if b > 0]
    )
    # Independent sequential choice. Check the emitted glyph before removal.
    condition = -1.0 if reverse else 1.0
    cells = []
    while remaining:
        winner = max(remaining, key=lambda i: condition * reply.values[i - 1][1])
        actual = table.rows[winner - 1].ink
        cells.append(actual)
        remaining.remove(table.receive(actual))
    packet, feedback = table.transmit(cells)
    if feedback != wanted:
        raise ValueError("Order is not the conditional mode")
    return packet, feedback


def question(q, entry, alphabet, archive):
    img = ledger.picture(q)
    assert entry["question"] == q["question"]
    meta = entry["explicit"]["photo"]
    p = meta["probabilities"]
    assert len(p) == 3 and min(p) >= 0 and isclose(sum(p), 1.0, abs_tol=2e-6)
    where = fovea.Where(**meta["point"]["point"])
    bounds, crop = (
        fovea.extract(img, where.x, where.y) if where.accepted else (None, None)
    )
    hit = alphabet.read(img, where.x, where.y) if crop is not None else None
    focus = subject.Point(where, bounds, crop, hit)
    got = model.Question(focus, tuple(p))
    same(meta, got.record())
    assert entry["delegate"] == (got.task == "other")
    assert entry["heading"] == (
        archive.put(Carrier.make(lexicon(), focus.stream)) if focus.crop else None
    )
    return got


def replay(book, row, turns, prior, alphabet, archive, counts):
    controls = records.supplied(book, row)
    if not controls:
        assert len(prior) == 4 and all(r is None for r in prior)
    for q, item, old in zip(row["questions"], turns, prior, strict=True):
        decision = question(q, item, alphabet, archive)
        query = item["explicit"]
        actual, state = run.ui.lookup(book, decision)
        assert state == query["state"]
        ans = item["actual"]
        if actual is None:
            assert (
                ans,
                query["page"],
                query["marks"],
                query["packet"],
                query["rows"],
                query["stop"],
            ) == (None, None, None, None, [], state)
        else:
            values = sheet(actual, ans["sheet"], False, query["page"])
            packet, choice = issued(actual, values, decision.reverse, archive)
            result = run.answer(archive, actual, choice, packet, "stop")
            same(ans["answer"], result)
            assert (
                query["packet"] == result["packet"]
                and query["marks"] == result["marks"]
            )
            assert query["rows"] == list(choice) and query["stop"] == "stop"
            counts["open"] += 1
        duration = query["seconds"]
        assert min(duration.values()) >= 0 and isclose(
            duration["total"],
            sum(duration[k] for k in ("book", "order", "question")),
            abs_tol=1e-8,
        )
        counts["questions"] += 1
        if old is None:
            assert item["conditional"] is None
            continue
        before = old["title"]["record"]
        head, reported = library.read_page(
            book, SimpleNamespace(complete=before["valid"], text=before["text"])
        )
        assert reported == old["status"] and q["question"] == old["question"]
        assert set(item["conditional"]) == set(records.VIEWS)
        for key, table in {"actual": head, **controls}.items():
            base = old["views"][key]
            reply = item["conditional"][key]
            if table is None:
                assert key == "actual" and base is None and reply is None
                continue
            assert reply["rgb"] == base["input"]["rgb"]
            values = sheet(table, reply["sheet"], key == "blind", reply["rgb"])
            packet, choice = issued(table, values, decision.reverse, archive)
            same(reply["selected"], run.answer(archive, table, choice, packet, "stop"))
            multiset = tuple(i for i in base["answer"]["actions"] if i != 0)
            packet, choice = issued(table, values, decision.reverse, archive, multiset)
            same(
                reply["permuted"],
                run.answer(archive, table, choice, packet, base["answer"]["stop"]),
            )
            assert Counter(reply["permuted"]["marks"]) == Counter(
                base["answer"]["marks"]
            )
            counts[key] += 1


def open_output(native, controls):
    info = c.read(run.CARDS, native)
    if info["controls"] != controls or info["bindings"] != run.bindings(
        info["weights"], controls
    ):
        raise ValueError("Expected different primary prediction")
    if set(info["files"]) != set(run.FILES):
        raise ValueError("Missing outputs")
    for name, h in info["files"].items():
        c.check(run.FOLDER / name, h)
    return info


def bind(native, controls):
    begin = c.start()
    if run.SEAL.exists():
        raise FileExistsError(run.SEAL)
    info = open_output(native, controls)
    files = dict(info["bindings"])
    files.update(c.pins([d.R / "seal.py", run.CARDS]))
    torch.set_num_threads(1)
    alphabet = fit.focus.alphabet.load(fit.verify(info["weights"])["alphabet"])
    panels = run.groups(controls, verify=True)
    iterator = c.consume(run.FOLDER / run.FILES[0], info["files"][run.FILES[0]])
    checks = {}
    with v.library() as book, ZipFile(run.FOLDER / run.FILES[1]) as z:
        archive = run.Archive(z, replay=True)
        for key, rows, arms in panels:
            counts = Counter()
            for j, row in enumerate(rows):
                emitted = next(iterator)
                assert emitted["group"] == key and emitted[
                    "source"
                ] == records.identity(row)
                prev = arms["remove"][j]["turns"] if key != "prior" else [None] * 4
                for q, answer in zip(
                    row["questions"], arms["original"][j]["turns"], strict=True
                ):
                    assert q["question"] == answer["question"]
                replay(book, row, emitted["turns"], prev, alphabet, archive, counts)
                if (j + 1) % 32 == 0:
                    print("checked", key, j + 1, len(archive.keys), flush=True)
            assert (
                counts["questions"] == 4 * len(rows) == info["panels"][key]["questions"]
            )
            if key != "prior":
                assert all(counts[k] == 4 * len(rows) for k in d.pages.VIEWS)
            checks[key] = counts
        assert next(iterator, None) is None and archive.finish() == info["packets"]
    c.verify(files)
    record = dict(
        bindings=files,
        source=c.read(compare.OUT, controls)["source"],
        native=native,
        controls=controls,
        checks=checks,
        packets=info["packets"],
        cost=c.cost(begin),
    )
    print("sealed", c.save(run.SEAL, record), checks, record["cost"], flush=True)


def authorize(pin):
    closed = c.read(run.SEAL, pin)
    c.verify(closed["bindings"])
    info = open_output(closed["native"], closed["controls"])
    assert closed["bindings"][str(run.CARDS)] == closed["native"]
    assert closed["bindings"][str(d.R / "seal.py")] == c.sha(d.R / "seal.py")
    assert closed["source"] == c.read(compare.OUT, closed["controls"])["source"]
    assert closed["packets"] == info["packets"]
    panels = run.groups(closed["controls"], verify=False)
    predicted = iter(c.consume(run.FOLDER / run.FILES[0], info["files"][run.FILES[0]]))
    cases = {}
    for key, rows, arms in panels:
        assert closed["checks"][key]["questions"] == 4 * len(rows)
        current = [next(predicted) for _ in rows]
        assert all(
            x["source"] == records.identity(row) and x["group"] == key
            for x, row in zip(current, rows, strict=True)
        )
        cases[key] = (rows, arms, current)
    assert next(predicted, None) is None
    return closed, info, cases


if __name__ == "__main__":
    bind(*sys.argv[1:])
