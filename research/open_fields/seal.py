"""Verify every issue or refusal before joining any test label."""

from collections import defaultdict, Counter
from itertools import groupby
import sys
from zipfile import ZipFile

import torch
import numpy as np

from equisymbol.document_eye import field_directory as d, field_station as station
from . import study as h
from .study import c, base as f


def collapse(law):
    return bytes(a for a, _ in groupby(map(int, law.argmax(-1))) if a)


def labels(index):
    lookup = defaultdict(list)
    for i, p in enumerate(index.probs):
        path = collapse(p)
        assert index.readings[i] == path
        lookup[path].append(i)
    return lookup


def contents(question, record, key, state, volume, known, queue, count):
    assert set(record["answers"]) == set(h.METHOD)
    assert record["q"] == question
    req = d.Request.take(state, key)
    assert d.pages.identity(req.photo) == question["rgb"]
    path = collapse(req.law)
    assert req.path == path
    hits = known.get(path, [])
    eligible = 5 <= len(path) <= 16 and len(hits) == 1
    idx = hits[0] if eligible else None
    if (
        idx is not None
        and question["task"] == "date"
        and volume.index.fields[idx].tag is None
    ):
        idx = None
    rank = volume.index.ask(req, methods=("edit", "agreement"))
    for k, reply in record["answers"].items():
        assert reply["request"] == req.key()
        assert k == reply["match"]["method"] == reply["search"]
        assert reply["document"] == volume.index.pdf
        assert reply["state"] == volume.index.state
        assert reply["release"] == h.CHECK
        assert (
            reply["edition"] == question["book"] and reply["task"] == question["task"]
        )
        assert reply["sha256"]["question.png"] == question["picture"]
        choice = reply["match"]["index"]
        if k == "unique":
            assert choice == idx and reply["match"]["score"] == float(idx is not None)
        else:
            assert rank[k] == d.Match(**reply["match"])
        count["decisions"] += 1
        if choice is None:
            assert reply["citation"] is reply["output"] is reply["entry"] is None
            assert reply["stop"] == "empty" and reply["status"] == "no_match"
            assert set(reply["sha256"]) == {"question.png"}
            count["refusals"] += 1
            continue
        spot = volume.index.fields[choice]
        assert reply["entry"] == d.names(spot)
        assert reply["reading"] == d.visual(volume.index.readings[choice])
        assert reply["citation"]["pdf"] == volume.index.pdf
        assert reply["citation"]["number"] == spot.sheet
        assert reply["citation"]["rgb"] == reply["raster"]
        queue[question["book"], spot.sheet].append((spot, reply))


def packet(bank, spot, record, pic, names, count):
    info = record["output"]
    crops = [pic.crop(spot.head)]
    tagged = record["task"] == "date" and spot.tag is not None
    if tagged:
        crops.append(pic.crop(spot.tag))
        a = np.asarray(info["tag"]["cells"])
        assert a.shape == (2, 12) and np.isfinite(a).all() and a.min() >= 0
        assert np.allclose(a.sum(1), 1, rtol=0, atol=1e-6)
        assert info["tag"]["text"] == "".join("0123456789OE"[i] for i in a.argmax(1))
    else:
        assert info["tag"] is None
    complete = tagged or record["task"] == "entry"
    assert record["stop"] == ("complete" if complete else "empty")
    assert record["status"] == ("ready" if complete else "no_label")
    files = {"heading.png": d.png(crops[0])}
    if tagged:
        files["label.png"] = d.png(crops[1])
    expected = d.Folio(tuple(d.Glyph.from_image(z) for z in crops))
    restored = d.Carrier.receive(d.lexicon(), bank.read(info["files"]["answer.eqg"]))
    assert not restored.corrections and restored.ink == expected
    assert expected.fingerprint == info["fingerprint"]
    assert len(restored.unidentified) == info["unassigned"] and info["cells"] == len(
        crops
    )
    image, boxes = d.eye.print_run.proof(restored.ink)
    assert [list(b) for b in boxes] == info["rectangles"]
    files["answer.png"] = d.png(image)
    files["answer.eqg"] = d.Carrier.make(d.lexicon(), expected).payload
    assert set(files) == set(info["files"])
    assert set(record["sha256"]) == set(files) | {"question.png", "original.png"}
    for name, raw in files.items():
        key = c.digest(raw)
        assert (
            info["files"][name] == record["sha256"][name] == key
            and bank.read(key) == raw
        )
        names.add(key)
    count["packets"] += 1
    count["marks"] += len(crops)
    count["unassigned"] += len(restored.unidentified)


def main(pin):
    t, bind = h.open_stage(
        "seal",
        h.R / "seal.py",
        h.R / "emit.py",
        h.path("sources"),
        h.path("responses"),
        f.S / "field_directory.py",
        f.S / "field_station.py",
        f.S / "field_accept.py",
        f.path("check"),
    )
    torch.set_num_threads(1)
    output = h.get("responses", pin)
    source = h.get("sources", output["sources"])
    assert output["check"] == h.CHECK
    app = station.Desk.load(h.CHECK)
    lookup = {k: labels(v.index) for k, v in app.editions.items()}
    queue = defaultdict(list)
    stats = Counter()
    queries = h.rows(source, h.QUESTIONS)
    answers = h.rows(output, h.ANSWERS)
    with ZipFile(h.private(source, h.PICTURES)) as prompts:
        for q, r in zip(queries, answers, strict=True):
            raw = prompts.read(q["picture"] + ".png")
            assert c.digest(raw) == q["picture"]
            k = q["book"]
            contents(q, r, raw, app.net, app.editions[k], lookup[k], queue, stats)
    print("source and path replay", len(queries), flush=True)
    names = set()
    with ZipFile(h.private(output, h.PIXELS)) as pixels:
        for (book, page), responses in sorted(queue.items()):
            view = app.editions[book].render(page)
            rgb, encoded = d.pages.identity(view), c.digest(d.png(view))
            for item, row in responses:
                assert row["raster"] == rgb and row["sha256"]["original.png"] == encoded
                packet(pixels, item, row, view, names, stats)
        assert len(names) == len(pixels.namelist()) and names == set(pixels.namelist())
    assert (
        stats["decisions"] == stats["packets"] + stats["refusals"] == 3 * len(queries)
    )
    assert output["delivered"] == stats["decisions"] and output["images"] == len(names)
    assert output["questions"] == source["questions"] == len(queries)
    h.publish(
        "seal",
        t,
        bind,
        sources=output["sources"],
        responses=pin,
        checked=True,
        counts=stats,
        pages=len(queue),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
