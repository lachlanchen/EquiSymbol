"""Reconstruct every original photograph, page, question and resulting pair of films."""

from collections import Counter
from io import BytesIO
import sys
from zipfile import ZipFile
from PIL import Image

from equisymbol.visual_dialogue import print_run
from . import emit, reserve, study as s
from .study import c
from .emit import CHANNELS


FILES = (*emit.FILES, s.R / "seal.py")
ROWS = "replies.jsonl.gz"


def summary(book, files, name, card):
    stream, pic = name + ".eqg", name + ".png"
    assert card["packet"] == files[stream] and card["png"] == files[pic]
    wire = emit.Carrier.receive(emit.lexicon(), book.read(card["packet"]))
    assert wire.corrections == 0 and card["marks"] == len(wire.ink) == len(
        card["boxes"]
    )
    assert len(wire.unidentified) == card["unidentified"]
    assert card["text"] == (None if wire.unidentified else "".join(wire.characters))
    if card["text"] is not None:
        assert emit.vocabulary().decode(card["addresses"]) == card["text"]
    else:
        assert card["addresses"] is None
    with Image.open(BytesIO(book.read(card["png"]))) as shown:
        assert print_run.recover(shown, card["boxes"]) == wire.ink
    return wire.ink


def check(entry, z, request, page, network, release, article, cached):
    cmd, j, q = request
    base = dict(
        i=article["ordinal"],
        uid=article["id"],
        collection=article["key"],
        slot=j,
        face=entry["face"],
        mode=cmd,
        network=network,
        source=entry["page"],
        seconds=entry["seconds"],
    )
    assert (
        cmd == entry["mode"]
        and j == entry["slot"]
        and entry["question"] == emit.fingerprint(q)
    )
    assert entry["original"] == emit.fingerprint(page)
    if "error" in entry:
        assert "output" not in entry
        return dict(base, failed=True, role="error", available=False)
    card = entry["output"]
    doc = entry["document"]
    files = entry["files"]
    role = card["action"]
    assert (card["network"], card["reader"]) == (network, release)
    assert role in (
        ("quote", "learned", "declined")
        if network == "bilingual"
        else ("quote", "learned")
    )
    assert card["number"] == card["turn"] == entry["turn"] + 1
    assert card["turn"] == (2 if cmd == "history" else 1)
    assert not card["previous"] or cmd == "history"
    assert card["location_history"] == (cmd == "history" and network == "english")
    assert (
        0 <= card["probability"] <= 1.00001
        and card["page"] == doc["packet"]
        and card["page_marks"] == doc["marks"]
    )
    assert doc["marks"] <= 4096 and card["question"]["marks"] <= 256
    key = (doc["packet"], doc["png"])
    assert files["page.eqg"] == key[0] and files["page.png"] == key[1]
    if key not in cached:
        paper = summary(z, files, "page", doc)
        cached[key] = (paper, doc["boxes"])
    paper, boxes = cached[key]
    assert boxes == doc["boxes"]
    summary(z, files, "question", card["question"])
    raw = summary(z, files, "source", card["source"])
    proposed = summary(z, files, "answer", card["answer"])
    assert 1 <= len(raw) == len(proposed) <= 96
    interval = card["evidence"]
    left = right = rects = None
    if role == "quote":
        left, right = interval["start"], interval["stop"]
        assert 0 <= left < right <= len(paper) and raw.cells == paper.cells[left:right]
        rects = interval["boxes"]
        assert (
            rects == boxes[left:right] and interval["preview"] == files["context.png"]
        )
        if entry["face"] != "digital":
            with Image.open(BytesIO(page)) as im:
                assert print_run.recover(im, rects) == raw
    else:
        assert interval is None and raw == proposed
    return dict(
        base,
        failed=False,
        available=role != "declined" and card["answer"]["text"] is not None,
        role=role,
        text=card["answer"]["text"],
        probability=card["probability"],
        previous=card["previous"],
        location_history=card["location_history"],
        evidence=rects,
        span=[left, right],
        mark=card["page"],
        request=card["question"]["packet"],
        original=files["source.eqg"],
        delivered=files["answer.eqg"],
        original_png=files["source.png"],
        delivered_png=files["answer.png"],
    )


def transport(values):
    assert len(values) == 3 and sorted(v["mode"] for v in values) == sorted(CHANNELS)
    if any(v["failed"] for v in values):
        return "missing"
    keys = "available role text span mark request original delivered original_png delivered_png".split()
    return (
        "same"
        if all(all(v[k] == values[0][k] for k in keys) for v in values)
        else "changed"
    )


def validate(network, run, docs):
    fonts = emit.font_bank()
    out = []
    triples = Counter()
    clocks = Counter()
    with ZipFile(reserve.RAW) as images:
        for i, d in enumerate(docs):
            cached = {}
            with ZipFile(s.file(run, emit.name(network, i))) as z:
                rows = emit.read(z, i, d, network, run["bindings"])["results"]
                assert len(rows) == 22
                for key in z.namelist():
                    if key != "index.json":
                        assert c.digest(z.read(key)) == key
                calls = iter(rows)
                cases = []
                for view, page, donor, sequence in emit.requests(
                    docs, images, fonts, i
                ):
                    for turn, req in enumerate(sequence):
                        row = next(calls)
                        assert (
                            row["turn"] == turn
                            and row["face"] == view
                            and row["page"] == donor
                        )
                        entry = check(
                            row, z, req, page, network, run["reader"], d, cached
                        )
                        cases.append(entry)
                        clocks[entry["mode"]] += entry["seconds"]
                assert next(calls, None) is None and len(cases) == 22
                for j in range(2):
                    triples[
                        transport(
                            [
                                a
                                for a in cases
                                if a["slot"] == j and a["face"] == "digital"
                            ]
                        )
                    ] += 1
                out.extend(cases)
                if not (i + 1) % 32:
                    print("checked", network, i + 1, flush=True)
    assert len(out) == 5632 and sum(triples.values()) == 512
    for k, v in clocks.items():
        assert abs(v - run["clock"][k]["sum"]) < 1e-7
    return out, dict(triples)


def main(selection, eng, *bi):
    t, b = s.begin(
        "seal",
        *FILES,
        s.path("english"),
        *([s.path("bilingual")] if bi else []),
        c.BASE / "shared-turns/check.json",
    )
    from research.shared_turns import study as prior

    chosen = prior.read("check", selection)
    assert bool(chosen["admitted"]) == bool(bi) and len(bi) <= 1
    rows = []
    masks = {}
    runs = dict(zip(("english", "bilingual"), (eng, *bi)))
    base = s.read("english", eng)
    docs = reserve.sources(s.read("source", base["source"]))
    for k, pin in runs.items():
        run = s.read(k, pin)
        assert run["source"] == base["source"]
        v, q = validate(k, run, docs)
        rows.extend(v)
        masks[k] = q
    files = {ROWS: c.rows(s.W / ROWS, rows)}
    assert list(s.rows(dict(files=files), ROWS)) == rows
    s.finish(
        "seal",
        t,
        b,
        runs=runs,
        selection=selection,
        source=base["source"],
        transport=masks,
        answers=len(rows),
        files=files,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
