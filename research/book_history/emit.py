"""Hold every selected packet private until all six routes have closed."""

from collections import Counter
import sys
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from radial.ilm.tokens import vocabulary
from equisymbol.document_eye import history as m, plate_index as scan
from . import directory as catalog, study as h
from .study import c, ed

LEDGER = "responses.gz"
IMAGES = "streams.zip"
STAGES = ("parent", "single", "pair")
SCOPES = ("own", "both")
MODES = ("all", "last")


def pointers(fit, d):
    alphabet = scan.names.Alphabet.load(h.file(d, catalog.ALPHABET))
    yield STAGES[0], m.Pointer(m.gaze.Reader.load(pin=m.BASE_PIN).net, alphabet)
    for tag in STAGES[1:]:
        spec = fit["models"][tag]
        yield tag, m.Pointer(m.Focus.load(spec["path"], spec["state"]), alphabet)


def value(question):
    text = question["text"]
    if question["print"] == "standard":
        return text
    assert question["print"] == "camera" and 1 <= question["damage"] <= 26
    return m.png(m.ink.snapshot(text, serif=True, damage=question["damage"]))


def channels(text):
    yield "text", text
    yield "ids", list(vocabulary().encode(text))
    sign = m.ink.typeset(text)
    yield "cells", sign
    packet = m.Carrier.make(m.lexicon(), sign)
    yield "eqg", packet.payload
    yield "picture", m.png(m.ink.compose(sign))


def scope(key, edition):
    if key not in SCOPES:
        raise ValueError("Unknown scope")
    return edition if key == "own" else None


def solve(pointer, question, index):
    t = perf_counter()
    request = pointer.read(value(question))
    middle = perf_counter()
    selections = {}
    for name in SCOPES:
        for mode in MODES:
            match = index.rank(request, scope(name, question["edition"]), mode)
            selections[name + "_" + mode] = match
    return dict(
        question=request,
        selections=selections,
        look_s=middle - t,
        ranking_s=perf_counter() - middle,
    )


def produce(questions, fit, d, index):
    rows = [
        dict(i=i, edition=q["edition"], responses={}) for i, q in enumerate(questions)
    ]
    transports = Counter()
    issued = {}
    sources = {k: ed.book(k) for k in h.BOOKS}
    sensor = scan.camera()
    elapsed = []

    def write(out):
        with ZipFile(out, "w") as stream:
            for name, reader in pointers(fit, d):
                for i, q in enumerate(questions):
                    answer = solve(reader, q, index)
                    rows[i]["responses"][name] = answer
                    if i % 120 == 119:
                        print(name, i + 1, len(issued), flush=True)
                    if q["print"] == "standard" and q["kind"] == "direct":
                        for k, v in channels(q["text"]):
                            assert (
                                m.ink.visual_hash(m.picture(v))
                                == answer["question"]["rgb"]
                            )
                            if i < 6 or i in range(len(rows) // 2, len(rows) // 2 + 6):
                                assert reader.read(v) == answer["question"]
                                transports["full_" + k] += 1
                            transports[k] += 1
                    for match in answer["selections"].values():
                        if match["status"] != "ready":
                            assert match["answer"] is None
                            continue
                        chosen = match["answer"]
                        code = f'{chosen["edition"]}/{chosen["page"]}'
                        if code not in issued:
                            t = perf_counter()
                            _, reply = index.issue(
                                sensor, sources, answer["question"], match
                            )
                            elapsed.append(perf_counter() - t)
                            for key, data in reply.files.items():
                                stream.writestr(code + "/" + key, data)
                            issued[code] = {
                                k: reply.record[k] for k in ("boxes", "sha256")
                            }
                        match["packet"] = code

    c.install(h.W / IMAGES, write)
    return rows, issued, dict(transports), elapsed


def main(directory, train):
    tick, bind = h.begin(
        "emit",
        h.R / "emit.py",
        h.R / "directory.py",
        h.S / "history.py",
        h.S / "plate_index.py",
        h.path("directory"),
        h.path("fit"),
        h.path("review"),
        h.V / "point_and_read.py",
        h.V / "shape_names.py",
        "equisymbol/visible_reply.py",
        "radial/stream_exchange.py",
        "radial/ilm/tokens.py",
    )
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    d, index = catalog.get(directory)
    fit = h.read("fit", train)
    lessons = h.read("lessons", fit["lessons"])
    assert lessons["review"] == d["review"]
    locked = h.read("review", d["review"])
    prompts = list(c.consume(h.W / "test.gz", locked["files"]["test.gz"]))
    assert len(prompts) == sum(r["total"] for r in locked["books"].values())
    rows, addresses, channels, elapsed = produce(prompts, fit, d, index)
    c.rows(h.W / LEDGER, rows)
    c.save(h.W / "packets.json", addresses)
    h.publish(
        "emit",
        tick,
        bind,
        fit=train,
        directory=directory,
        review=d["review"],
        calls=len(rows) * len(STAGES),
        issued=sum(
            "packet" in match
            for row in rows
            for a in row["responses"].values()
            for match in a["selections"].values()
        ),
        logical=len(rows) * len(STAGES) * len(SCOPES) * len(MODES),
        different_packets=len(addresses),
        files=h.seal(LEDGER, IMAGES, "packets.json"),
        transports=channels,
        fresh_s=sum(elapsed),
        fresh_median_s=float(np.median(elapsed)) if elapsed else None,
        median_ms={
            k: {
                field: 1000 * float(np.median([r["responses"][k][field] for r in rows]))
                for field in ("look_s", "ranking_s")
            }
            for k in STAGES
        },
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
