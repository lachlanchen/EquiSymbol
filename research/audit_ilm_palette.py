"""Independently reconstruct key transforms, reader distributions and original-pixel returns."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys
from zipfile import ZipFile
import fitz
import numpy as np
import torch
from radial.ilm import ink, point
from radial.stream_folio import Folio, Glyph
from research.check_book_point import source_lines, verify_cell
from research.check_book_point_laws import measure
from research import emit_ilm_palette as run
from research.emit_ilm_palette import (
    book,
    enrolled,
    sha,
    check,
    digest,
    unpack,
    read,
    write,
    FACES,
    MODES,
    PARENTS,
)

VERIFIED = run.HOME / "verification.json"


def coordinate(v):
    flat = v[:, :256].astype("f8")
    flat = flat / np.sqrt(np.square(flat).sum(axis=1, keepdims=True)).clip(min=1.0)
    return np.column_stack((flat, v[:, 258].astype("f8") / 255, np.ones(len(v))))


def assigns(marks, palette, fitted):
    # Reference centroid search by direct distance and simplex scores by
    # reverse cumulative contrasts, without the inference argmax code.
    x, t = map(coordinate, (marks, palette.centers))
    nearest = np.argmin(np.square(x[:, None] - t).sum(-1), axis=1)

    def recover(w):
        j = np.arange(1, len(t))
        z = (x @ w) / np.sqrt(j * (j + 1))
        score = np.zeros((len(x), len(t)))
        score[:, 1:] -= z * j
        score[:, :-1] += np.cumsum(z[:, ::-1], axis=1)[:, ::-1]
        return np.argmax(score, axis=1)

    align = recover(palette.codes.astype("f8") * palette.scales.astype("f8"))
    return nearest, align, recover(fitted)


def transform(cases, face, frames, codes, fitted, expected, census):
    n = len(cases)
    raw = np.zeros((n, 24, 268), dtype=np.uint8)
    lengths = []
    for i, case in enumerate(cases):
        key = case["images"][face]
        png = frames.read(key["ink"] + ".png")
        strip = Folio.read(png)
        length = len(strip)
        lengths.append(length)
        raw[i, :length] = ink.key(strip.cells)
        check(
            length == case["length"]
            and strip.fingerprint == key["ink"]
            and digest(png) == key["frame"]
            and digest(raw[i, :length].tobytes()) == key["measure"],
            "key roll",
        )
    lengths = np.array(lengths, dtype=np.int32)
    positions = np.arange(24)[None] < lengths[:, None]
    active = raw[positions]
    check(
        np.all(np.any(active[:, :256], axis=1)) and len(active) == expected["marks"], "nonempty images"
    )
    nearest, align, original = assigns(active, codes, fitted)
    changes = int((align != original).sum())
    check(changes == expected["anti_alias"], "quantization count")
    census[face + "_marks"] += len(active)
    census[face + "_quantization_disagreements"] += changes
    output = {"raw": raw}
    for mode, ind in (("align", align), ("nearest", nearest)):
        q = raw.copy()
        q[:, :, :266][positions] = codes.centers[ind]
        check(np.array_equal(raw[:, :, -2:], q[:, :, -2:]), "protected order")
        output[mode] = q
    return output, lengths


def numeric(net, field, keys, lengths, decisions, stats):
    with torch.inference_mode():
        requests = point.Request(*[torch.as_tensor(a)[None] for a in (keys, lengths)])
        values = net.describe(field, requests)
        scores = net.scores(values, field.lines)[0]
        measure(scores, decisions, stats)


def verify(doc, allocation, source, case, rec, states, nets, frames, old, totals, numerical):
    leaf = source["pdf_page"]
    check(
        rec["page"] == leaf == allocation["page"] == case["page"]
        and source["source"] == allocation["source"] == case["source"],
        "original leaf",
    )
    check(rec["split"] == case["split"] == allocation["part"] == source["part"], "cohort")
    im = book.render(doc[leaf - 1], source).convert("RGBA")
    with np.load(book.plan.data_path(allocation), allow_pickle=False) as data:
        x, b, line_index = data["phase"], data["phase_boxes"], data["phase_lines"]
        oldq, oldl = data["query"], data["length"]
        check("answers" not in data.files, "unmarked inputs")
    field = source_lines(x, line_index)
    pixels = [Glyph.from_image(im.crop(tuple(a))) for a in b.tolist()]
    actual = sha256(b"folio/1")
    for c in pixels:
        actual.update(bytes.fromhex(c.digest))
    check(actual.hexdigest() == rec["page_sha"] == allocation["visual"]["phase"], "physical page")
    ids = [v[k] for k in ("id", "alternative") for v in allocation["cases"]]
    questions = case["queries"]
    check(
        [q["id"] for q in questions] == ids
        and [q["positive"] for q in questions] == [True] * (len(ids) // 2) + [False] * (len(ids) // 2),
        "case order",
    )
    n = 0
    prior = {}
    canonical = None
    for f, face in enumerate(FACES):
        legacy = [v for v in old if v["face"] == face]
        counts = rec["marks"][face]
        variants, lengths = transform(questions, face, frames, *states, counts, totals)
        check(np.array_equal(lengths, oldl), "length conservation")
        if face in book.FACES:
            check(
                np.array_equal(variants["raw"], oldq[:, f]) and [v["query"] for v in legacy] == ids,
                "first experiment's keys",
            )
        if face == "ordinary":
            canonical = variants["raw"]
        for mode in MODES:
            active = variants[mode]
            if mode != "raw":
                diff = (active != variants["raw"]).any(-1)
                check(
                    np.sum(diff) == counts[mode + "_changed_marks"]
                    and np.sum(diff.any(-1)) == counts[mode + "_changed_questions"]
                    and np.sum((active == canonical).all(axis=(1, 2))) == counts[mode + "_canonical"],
                    "key transformations",
                )
            if face == "ordinary":
                check(np.array_equal(active, canonical), "changed prototype")
            for parent in PARENTS:
                for start in range(0, len(lengths), 4):
                    q, ln = active[start : start + 4], lengths[start : start + 4]
                    batch = rec["batches"][n]
                    check(
                        (face, mode, parent, start)
                        == tuple(batch[key] for key in ("face", "mode", "parent", "start")),
                        "batch ordering",
                    )
                    check(batch["inputs"] == digest(ln.tobytes() + q.tobytes()), "model arguments")
                    y = batch["replies"]
                    check(len(y) == len(ln), "request count")
                    if legacy and (mode == "raw" or face == "ordinary"):
                        check(
                            y == [z["arms"][parent] for z in legacy[start : start + 4]],
                            "matched earlier records including original pixels",
                        )
                        totals["historical"] += len(y)
                    # Audit all distinct emitted laws. A reuse is trustworthy only
                    # when the inputs, model and EVERY bit of the answer agree.
                    ref = prior.setdefault((parent, tuple(ln), q.tobytes()), n)
                    check(ref == batch["reuse"], "batch provenance")
                    if ref == n:
                        numeric(nets[parent], field, q, ln, y, numerical)
                        totals["evaluated"] += len(y)
                    else:
                        check(y == rec["batches"][ref]["replies"], "reused different action")
                        totals["reused"] += len(y)
                    for item in y:
                        for j, part in zip(item["index"], item["parts"], strict=True):
                            totals[
                                "returned" if verify_cell(j, part, pixels, b, line_index) else "refused"
                            ] += 1
                    n += 1
    check(n == len(rec["batches"]), "page completion")
    totals["pages"] += 1


def validated(pin, proof):
    check(sha(VERIFIED) == proof, "sealed verification")
    v = read(VERIFIED)
    check(v["native"] == pin and v["auditor"] == sha(Path(__file__)), "paired record")
    return run.sealed(pin)


def main(pin):
    start = book.begin()
    check(not VERIFIED.exists(), "verification already exists")
    source = run.sealed(pin)
    first = read(enrolled.PREPARE)["bindings"]
    _, paths = book.emitted(first["native"])
    states = run.authenticated(first["fit"])
    nets = run.restore(source["bindings"]["parents"])
    census = {}
    law = Counter()
    cases = list(unpack(enrolled.ROWS))
    rows = list(unpack(run.EMISSIONS))
    with fitz.open(book.AYTO) as doc, ZipFile(enrolled.IMAGES) as frames:
        for label in book.COHORT:
            totals = census[label] = Counter()
            a = enrolled.inputs(label)
            b = book.roster(sha(book.PREPARE), label)
            c = [r for r in cases if r["split"] == label]
            d = [r for r in rows if r["split"] == label]
            for page, s, q, r in zip(a, b, c, d, strict=True):
                old = list(unpack(paths[r["page"]]))
                verify(doc, page, s, q, r, states, nets, frames, old, totals, law)
                print(label, totals["pages"], totals["evaluated"], law["max"], flush=True)
            report = source["counts"][label]
            check(
                (totals["returned"] + totals["refused"]) == report["requests"] * 2
                and totals["evaluated"] == report["fresh"]
                and totals["reused"] == report["reused"],
                "recount",
            )
    check(
        sum(t["pages"] for t in census.values()) == len(cases) == len(rows) == 65
        and sum(t["evaluated"] * 2 for t in census.values()) == law["laws"],
        "all pages",
    )
    write(
        VERIFIED,
        dict(
            native=pin, auditor=sha(Path(__file__)), counts=census, numerical=law, cost=book.cost(start)
        ),
    )
    print(sha(VERIFIED), law)


if __name__ == "__main__":
    main(*sys.argv[1:])
