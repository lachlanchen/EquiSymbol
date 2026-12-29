"""Authenticate three private answer ledgers before admitting an answer key.

Rebuild the shortlist from integer edits without the production batch search.
Use the tested blank-interleaving kernel for inner products. Validate both
complete evidence packets at their original colours and every writing decision.
"""

from __future__ import annotations
from collections import Counter
from itertools import groupby
from math import isfinite
import sys
from zipfile import ZipFile

import numpy as np
from rapidfuzz.distance.Levenshtein import distance
import torch

from equisymbol.document_eye import field_directory as d, pages, library
from equisymbol.document_eye import ctc_match as k
from research.reading_glance import seal as images
from . import study as f, control, native, directory, wide
from .study import c

STAGE = "seal"
METHODS = ("agreement", "edit", "fixed")


def collapse(law):
    return bytes(int(x) for x, _ in groupby(np.argmax(law, axis=-1)) if x)


def text(seq):
    return "".join(chr(96 + x) for x in seq)


def tie_book(spot, i):
    x, y, u, v = spot.head
    return -spot.confidence, spot.sheet, y, x, v, u, i


def shortlist(fields, labels, order, query, restricted):
    candidates = []
    for i in order:
        name = labels[i]
        similarity = 0.0
        if query and name:
            similarity = 1.0 - distance(query, name) / max(len(query), len(name))
        candidates.append((i, similarity))
    if not restricted and len(candidates) > 64:
        candidates.sort(key=lambda r: (-r[1], tie_book(fields[r[0]], r[0])))
        candidates = candidates[:64]
    return [i for i, _ in candidates], np.asarray([v for _, v in candidates])


def overlaps(q, choices, norm):
    if not len(choices):
        return np.empty(0)
    weight = k.collision(q, choices)
    z = np.sqrt(k.collision(q, q)) * np.sqrt(norm)
    return np.minimum(np.divide(weight, z, out=np.zeros(len(z)), where=z > 0), 1.0)


def audit_table(book, labels, q, page, route, count):
    order = range(len(labels)) if page is None else book.by_page[page - 1]
    word = collapse(q)
    indices, edit = shortlist(book.fields, labels, order, word, page is not None)
    witness = route["table"]
    assert witness["indices"] == indices
    count["candidates"] += len(indices)
    # Different CTC representative for the same single spelling. Interpose a
    # blank at every pair of positions, even between unequal symbols.
    fixed = np.zeros(max(1, 2 * len(word) - 1), int)
    if len(fixed) > 256:
        # The observed frame sequence itself collapses to the same spelling.
        fixed = q.argmax(-1)
    elif word:
        fixed[::2] = list(word)
    assert collapse(np.eye(27)[fixed]) == word
    choices = book.probs[indices]
    norm = book.self_mass[indices]
    values = {
        "edit": edit,
        "agreement": overlaps(q, choices, norm),
        "fixed": overlaps(np.eye(27)[fixed], choices, norm),
    }
    assert set(values) == set(route["arms"]) == set(witness["scores"])
    for method, row in route["arms"].items():
        observed = np.array(witness["scores"][method], dtype=float)
        assert observed.shape == values[method].shape
        np.testing.assert_allclose(observed, values[method], atol=0, rtol=1e-12)
        best = max(observed, default=0.0)
        a = (
            min(
                (j for j, val in zip(indices, observed, strict=True) if val == best),
                key=lambda i: tie_book(book.fields[i], i),
                default=None,
            )
            if best > 0
            else None
        )
        assert row["match"] == dict(
            index=a, score=best, method=method, candidates=len(indices)
        )
        count["decisions"] += 1
        count["winning_ties"] += int(
            best > 0 and np.count_nonzero(observed == best) > 1
        )
        if a is None:
            assert row["packet"] is None and row["status"] == "no_match"
            assert row["stop"] == "empty" and row["entry"] is row["reading"] is None
        else:
            spot = book.fields[a]
            assert row["reading"] == text(labels[a])
            assert row["raster"] == book.details[spot.sheet - 1]["rgb"]
            assert row["entry"] == dict(
                sheet=spot.sheet,
                head=list(spot.head),
                tag=list(spot.tag) if spot.tag else None,
                confidence=spot.confidence,
                linked=spot.linked,
            )
    assert isfinite(route["selection_s"]) and route["selection_s"] > 0


def packet_keys(archive, seen, folder, hashes):
    result = {}
    for key, h in hashes.items():
        address = folder + "/" + key
        assert address not in seen
        seen.add(address)
        raw = archive.read(address)
        assert c.digest(raw) == h
        result[key] = raw
    return result


def audit_packets(source, book, edition, data, records, bank, seen, count):
    pdf = c.check(f.pdf(edition), book.pdf)
    ordered = sorted(
        (
            (book.fields[r["index"]].sheet, name, r)
            for name, r in records.items()
            if r["edition"] == edition
        )
    )
    with library.pdf(library.source(pdf)) as doc:
        assert len(doc) == len(book.details) == source["books"][edition]["book_pages"]
        for page, items in groupby(ordered, key=lambda a: a[0]):
            pic = library.render(doc, page - 1)
            assert pages.identity(pic) == book.details[page - 1]["rgb"]
            count["pages_reopened"] += 1
            for _, name, row in items:
                spot = book.fields[row["index"]]
                info = row["data"]
                assert row["seconds"] > 0
                raw = packet_keys(bank, seen, name, info["files"])
                expected = {"answer.eqg", "answer.png", "heading.png"}
                crops = [pic.crop(spot.head)]
                assert raw["heading.png"] == d.png(crops[0])
                if row["task"] == "date" and spot.tag is not None:
                    crops.append(pic.crop(spot.tag))
                    expected.add("label.png")
                    assert raw["label.png"] == d.png(crops[-1])
                    p = np.array(info["tag"]["cells"])
                    assert p.shape == (2, 12) and np.all(p >= 0)
                    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
                    assert info["tag"]["text"] == "".join(
                        "0123456789OE"[i] for i in p.argmax(1)
                    )
                    count["date_crops"] += 1
                else:
                    assert info["tag"] is None
                assert set(raw) == expected
                received = d.Carrier.receive(d.lexicon(), raw["answer.eqg"])
                assert not received.corrections
                actual = d.Folio(tuple(d.Glyph.from_image(p) for p in crops))
                assert len(crops) == info["cells"]
                assert (
                    actual.fingerprint == info["fingerprint"] and received.ink == actual
                )
                assert len(received.unidentified) == info["unassigned"]
                proof, boxes = d.eye.print_run.proof(received.ink)
                assert d.png(proof) == raw["answer.png"]
                assert [list(t) for t in boxes] == info["rectangles"]
                data[name] = info["tag"]["text"] if info["tag"] else None
                count["packets"] += 1
                count["cells"] += len(crops)
                count["without_token"] += len(received.unidentified)


def indexed(reader, release, src, requests):
    records = c.read(f.W / native.FILES, reader["files"][native.FILES])
    called = f.rows(reader, native.OUTPUTS)
    assert len(called) == len(requests) == reader["questions"] == 832
    count = Counter()
    data = {}
    used = set()
    media = set()
    with (
        ZipFile(f.private(src, f.VIEWS)) as shots,
        ZipFile(f.private(reader, native.LAW)) as laws,
        ZipFile(f.private(reader, native.MEDIA)) as copies,
    ):
        assert {f"{i}.bin" for i in range(len(requests))} == set(laws.namelist())
        assert len(laws.namelist()) == len(requests)
        assert {r["sha"] + ".png" for r in requests} == set(shots.namelist())
        assert len(set(shots.namelist())) == len(shots.namelist())
        for key in f.NAMES:
            book = directory.load(reader["directory"], key, reader["sources"])
            assert book.state == reader["state"] == release["state"]
            labels = [collapse(row) for row in book.probs]
            assert labels == book.readings
            for i in range(0, len(labels), 32):
                x = book.probs[i : i + 32]
                assert np.array_equal(k.collision(x, x), book.self_mass[i : i + len(x)])
            count["fields"] += len(labels)
            audit_packets(src, book, key, data, records, copies, media, count)
            for i, (task, output) in enumerate(zip(requests, called, strict=True)):
                if task["edition"] != key:
                    continue
                assert task == output["source"] and task["i"] == i
                native.read_image(shots, task)
                raw = laws.read(f"{i}.bin")
                law = np.frombuffer(raw, np.float32).reshape(-1, 27)
                assert len(law) in (80, 240) and np.all(law >= 0)
                np.testing.assert_allclose(law.sum(1), 1, atol=1e-6)
                assert output["request"] == dict(
                    rgb=task["rgb"],
                    frames=len(law),
                    distribution=c.digest(raw),
                    reading=text(collapse(law)),
                )
                assert output["view_s"] > 0
                assert set(output["routes"]) == {"book", "given"}
                for scope, route in output["routes"].items():
                    page = task["supplied"] if scope == "given" else None
                    audit_table(book, labels, law, page, route, count)
                    for r in route["arms"].values():
                        if r["packet"] is None:
                            continue
                        here = r["match"]["index"]
                        pkt = f'{key}/{task["task"]}/{here}'
                        used.add(pkt)
                        obj = records[pkt]
                        assert (obj["index"], obj["edition"], obj["task"]) == (
                            here,
                            key,
                            task["task"],
                        )
                        assert r["packet"] == pkt and r["value"] == data[pkt]
                        complete = task["task"] == "entry" or data[pkt] is not None
                        assert r["status"] == ("ready" if complete else "no_label")
                        assert r["stop"] == ("complete" if complete else "empty")
                count["requests"] += 1
            print("checked", key, count["requests"], flush=True)
        assert set(copies.namelist()) == media and len(media) == len(copies.namelist())
    assert len(records) == reader["packets"] and set(data) == set(records) == used
    assert reader["decisions"] == count["decisions"] == 4992
    assert count["requests"] == 832
    return dict(count)


def second_law(path, score):
    if np.isneginf(path).all():
        return score
    # Positions in the two sorted lists. Independent stable permutation inverse.
    i, j = [np.argsort(np.argsort(-x, kind="stable")) + 2 for x in (path, score)]
    return (i + j) / (i * j)


def comparison(saved, sources, requests):
    blocks = f.rows(saved, control.ROWS)
    words = [r for r in requests if r["task"] == "entry"]
    assert len(words) == len(blocks) == saved["questions"] == 576
    observed = control.v.read("vectors", saved["vectors"])
    arrays, keys = control.order.vectors(observed, control.encode.BOOKS)
    _, ranges, _, _ = control.v.books(observed["books"])
    pageset = arrays["pages"]
    assert len(pageset) == saved["pages"] == len(keys["pages"])
    all_inputs = f.rows(sources, f.INPUTS)
    counts = Counter()
    with np.load(f.private(saved, control.MATRICES), allow_pickle=False) as matrix:
        scores = matrix["scores"]
        image, text_typed = matrix["picture"], matrix["typed"]
        assert list(scores.shape) == saved["matrix_shape"]
        assert image.shape == (576, 2048) and text_typed.shape == (288, 2048)
        for a in (image, text_typed):
            assert (
                a.dtype == np.float32
                and np.max(np.abs(np.linalg.norm(a, axis=1) - 1)) < 2e-5
            )
        for j, (task, report) in enumerate(zip(words, blocks, strict=True)):
            assert all(
                report[k] == task[k] for k in ("id", "i", "edition", "face", "rgb")
            )
            assert report["text"] == c.digest(all_inputs[task["i"]]["question"])
            lo, hi = ranges[task["edition"]]
            span = hi - lo
            assert (
                span == report["n"] == sources["books"][task["edition"]]["book_pages"]
            )
            assert report["sha"] == c.digest(scores[j].tobytes())
            assert np.isneginf(scores[j, :, span:]).all()
            vectors = image[j], text_typed[report["id"]]
            assert [c.digest(x.tobytes()) for x in vectors] == report["vectors"]
            path = scores[j, 0, :span]
            p, t = [(pageset @ z.astype(float))[lo:hi] for z in vectors]
            expected = (path, p, t, second_law(path, p), second_law(path, t))
            assert set(report["responses"]) == set(control.NAMES)
            for a, (name, x) in enumerate(zip(control.NAMES, expected, strict=True)):
                assert np.array_equal(x, scores[j, a, :span]) and not np.any(
                    np.isnan(x)
                )
                assert not np.any(np.isposinf(x))
                seq = sorted(range(span), key=lambda ix: (-x[ix], ix))
                top = [i + 1 for i in seq[:5] if np.isfinite(x[i])]
                assert report["responses"][name] == dict(
                    first=top[0] if top else None,
                    top=top,
                    ties=int((x == max(x)).sum()),
                )
                counts[name] += 1
    return dict(counts)


def verify_writer(saved, release, requests):
    issued = f.rows(saved, wide.DATA)
    items = [r for r in requests if r["task"] == "date"]
    assert len(items) == saved["requested"] == len(issued) == 256
    at = directory.load(saved["directory"], "ayto", saved["sources"]).details
    counts = Counter()
    seen = set()
    with ZipFile(f.private(saved, wide.INK)) as archive:
        for r, q in zip(issued, items, strict=True):
            assert r["query"] == q and q["edition"] == "ayto" and r["seconds"] > 0
            counts[r["status"]] += 1
            if r["status"] == "input_refused":
                assert "call" not in r and r["message"]
                continue
            assert r["status"] == "recorded"
            call = r["call"]
            state = call["record"]
            assert q["supplied"] == call["page"]
            assert at[q["supplied"] - 1]["rgb"] == call["source"] == state["view"]
            assert state["question"] == q["rgb"] and state["budget"] == 2560
            folder = f'{q["i"]}/{q["supplied"]}'
            assets = packet_keys(archive, seen, folder, state["files"])
            counts["steps"] += images.replay(state, assets)
        assert len(seen) == len(archive.namelist()) and seen == set(archive.namelist())
    assert counts["recorded"] == saved["recorded"]
    return dict(counts)


def load(first, second, third):
    records = []
    for key, pin in zip(
        ("native", "lookup", "wide"), (first, second, third), strict=True
    ):
        obj = f.get(key, pin)
        for file in obj["files"]:
            f.private(obj, file)
        records.append(obj)
    issued, lookup, written = records
    assert written["directory"] == issued["directory"]
    index = f.get("directory", issued["directory"])
    assert (
        issued["sources"] == lookup["sources"] == written["sources"] == index["sources"]
    )
    source = f.get("sources", issued["sources"])
    assert source["questions"] == 832
    return issued, lookup, written, index, source


def main(first, second, third):
    t, bind = f.begin(
        STAGE,
        f.R / "seal.py",
        f.R / "control.py",
        f.R / "native.py",
        f.R / "wide.py",
        f.path("native"),
        f.path("lookup"),
        f.path("wide"),
        f.path("directory"),
        f.path("sources"),
        "research/reading_glance/seal.py",
        *directory.FILES,
    )
    torch.set_num_threads(1)
    issued, lookup, written, index, source = load(first, second, third)
    queries = list(native.queries(source, index))
    primary = indexed(issued, index, source, queries)
    controls = comparison(lookup, source, queries)
    output = verify_writer(written, index, queries)
    f.publish(
        STAGE,
        t,
        bind,
        native=first,
        lookup=second,
        wide=third,
        directory=issued["directory"],
        sources=issued["sources"],
        checked=dict(primary=primary, controls=controls, writer=output),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
