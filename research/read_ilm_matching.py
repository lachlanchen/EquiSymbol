"""Closed reference-free reader replay with verified, complete-batch sharing."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from time import perf_counter
import sys
from zipfile import ZipFile

import fitz
import numpy as np

from radial.ilm import matching as mt, ink
from research import audit_ilm_palette as checker
from research import emit_ilm_palette as old
from research import ilm_matching_fonts as plan
from research.emit_ilm_palette import (
    book,
    enrolled,
    read,
    sha,
    write,
    pack,
    unpack,
    digest,
    check,
    FACES,
)
from research.check_ilm_matching import confirm, RESULT as LETTERS, ROWS as FONTS

HOME = plan.HOME
CACHE = old.CACHE / "set"
DEST = CACHE / "predictions.jsonl.gz"
RECEIPT = HOME / "freeze.json"
ROUTES = ("align", "page", "split")


def bind(native, audit, letters):
    prev = checker.validated(native, audit)
    check(sha(LETTERS) == letters, "separate print assessment")
    r = read(LETTERS)
    check(
        r["rows"] == sha(FONTS) and all(sha(Path(f)) == v for f, v in r["bindings"].items()),
        "print evidence",
    )
    roster = plan.accepted(r["panel"])
    a = read(enrolled.PREPARE)["bindings"]["fit"]
    check(roster["fit"] == a, "identical adapter")
    return dict(
        native=native,
        audit=audit,
        letters=letters,
        parents=prev["bindings"]["parents"],
        palette=a,
        program=sha(Path(__file__)),
        code={
            str(p): sha(p)
            for p in map(
                Path,
                [
                    "radial/ilm/matching.py",
                    "research/check_book_point.py",
                    "research/check_book_point_laws.py",
                ],
            )
        },
    )


def projected(x, adapter):
    start = perf_counter()
    y, map_ = mt.collection(adapter, x)
    elapsed = perf_counter() - start
    a = x.reshape(-1, mt.WIDTH)
    samples = np.unique(a[a[:, : mt.INK].any(1), : mt.MEASURED], axis=0)
    check(tuple(map(bytes, samples)) == map_.samples, "sample set")
    confirm(samples, adapter, "align", map_)
    check(np.array_equal(x[..., mt.MEASURED :], y[..., mt.MEASURED :]), "positions")
    return y, dict(
        seconds=elapsed,
        distinct=len(samples),
        tied=not map_.unique,
        margin=map_.optimum.gap,
        changed=sum(i != j for i, j in zip(map_.columns, map_.local, strict=True)),
    )


def views(pages, frames, adapter, full):
    by_face = {}
    for face in FACES:
        all_ = [old.feature_views(frames, p["queries"], face, adapter, full) for p in pages]
        concat = np.concatenate([d[0]["raw"] for d in all_], axis=0)
        joint, diag = projected(concat, adapter)
        by_face[face] = dict(features=[], summary=diag)
        i = 0
        for known, lengths, _ in all_:
            x = known["raw"]
            page, pdiag = projected(x, adapter)
            size = len(x)
            by_face[face]["features"].append(
                (known, lengths, dict(align=known["align"], page=page, split=joint[i : i + size]), pdiag)
            )
            i += size
        check(i == len(joint), "concatenation")
    return by_face


def request(doc, page, enroll, source, prior, data, nets, stats, law):
    leaf = page["pdf_page"]
    check(
        enroll["page"] == source["page"] == prior["page"] == leaf
        and page["source"] == enroll["source"] == source["source"],
        "source assignment",
    )
    before = perf_counter()
    im = book.render(doc[leaf - 1], page).convert("RGBA")
    tape, x, lines, boxes = ink.features(book.scan_image(im))
    check(tape.fingerprint == prior["page_sha"] == source["visual"]["phase"], "physical stream")
    with np.load(book.plan.data_path(source), allow_pickle=False) as f:
        for key, t in [("phase", x), ("phase_lines", lines), ("phase_boxes", boxes)]:
            check(np.array_equal(f[key], t), "camera")
    stats["render"] += perf_counter() - before
    field = checker.source_lines(x, lines)
    earlier = {}
    base = {}
    for b in prior["batches"]:
        face = b["face"]
        known, lens, _, _ = data[face]
        j = b["start"]
        k = (b["parent"], lens[j : j + 4].tobytes(), known[b["mode"]][j : j + 4].tobytes())
        check(digest(k[1] + k[2]) == b["inputs"], "old inputs")
        check(earlier.setdefault(k, b["replies"]) == b["replies"], "ambiguous cache")
        base[(face, b["mode"], b["parent"], j)] = b["replies"]
    parts = {}
    batches = []
    fresh = {}
    marks = {}
    canonical, clen, _, _ = data["ordinary"]
    for face, (known, lens, modes, diag) in data.items():
        check(np.array_equal(lens, clen), "length alignment")
        marks[face] = dict(info=diag)
        for mode in ROUTES:
            q = modes[mode]
            if face == "ordinary":
                check(np.array_equal(q, canonical["raw"]), "changed anchor")
            marks[face][mode] = dict(
                count=len(q),
                original=int(np.all(q == canonical["raw"], axis=(1, 2)).sum()),
                changed=int(np.any(q != known["align"], axis=(1, 2)).sum()),
            )
            for parent, net in nets.items():
                for j in range(0, len(lens), 4):
                    keys = q[j : j + 4]
                    lengths = lens[j : j + 4]
                    k = (parent, lengths.tobytes(), keys.tobytes())
                    if k in earlier:
                        tag = "prior"
                        answers = earlier[k]
                    elif k in fresh:
                        tag = "shared"
                        answers = fresh[k]
                    else:
                        tag = "fresh"
                        times = []
                        raw = book.model_outputs(net, x, lines, keys, lengths, False, times)
                        stats["infer"] += sum(times)
                        answers = old.record(raw, parts, tape, boxes, lines)
                        fresh[k] = answers
                        checker.numeric(net, field, keys, lengths, answers, law)
                    if mode == "align":
                        check(
                            tag == "prior" and answers == base[face, mode, parent, j], "original answer"
                        )
                    check(len(answers) == len(keys), "complete batch")
                    for a in answers:
                        for idx, part in zip(a["index"], a["parts"], strict=True):
                            stats[
                                "returned"
                                if checker.verify_cell(idx, part, tape.cells, boxes, lines)
                                else "refused"
                            ] += 1
                    stats[tag] += len(answers)
                    stats["requests"] += len(answers)
                    batches.append(
                        dict(
                            parent=parent,
                            face=face,
                            mode=mode,
                            start=j,
                            condition=tag,
                            inputs=digest(k[1] + k[2]),
                            replies=answers,
                        )
                    )
    stats["pages"] += 1
    return dict(page=leaf, split=source["part"], page_sha=tape.fingerprint, marks=marks, batches=batches)


def emit(*args):
    start = book.begin()
    check(not DEST.exists() and not RECEIPT.exists(), "preserve archive")
    bound = bind(*args)
    adapter, full = old.authenticated(bound["palette"])
    nets = old.restore(bound["parents"])
    cases = list(unpack(enrolled.ROWS))
    previous = list(unpack(old.EMISSIONS))
    reports = []
    tally = {}
    joint = {}
    law = Counter()
    with fitz.open(book.AYTO) as doc, ZipFile(enrolled.IMAGES) as frames:
        for split in book.COHORT:
            enrolled_pages = [r for r in cases if r["split"] == split]
            prior = [r for r in previous if r["split"] == split]
            pages = book.roster(sha(book.PREPARE), split)
            sources = enrolled.inputs(split)
            tables = views(enrolled_pages, frames, adapter, full)
            tally[split] = tot = Counter()
            joint[split] = {face: v["summary"] for face, v in tables.items()}
            for ix, (pg, e, s, p) in enumerate(zip(pages, enrolled_pages, sources, prior, strict=True)):
                data = {f: v["features"][ix] for f, v in tables.items()}
                reports.append(request(doc, pg, e, s, p, data, nets, tot, law))
                print(
                    split,
                    len(reports),
                    tot["fresh"],
                    tot["requests"],
                    round(perf_counter() - start, 2),
                    flush=True,
                )
            check(
                tot["requests"]
                == tot["prior"] + tot["shared"] + tot["fresh"]
                == (tot["returned"] + tot["refused"]) // 2,
                "complete output",
            )
    check(
        sum(t["requests"] for t in tally.values()) == 27504
        and len(reports) == len(cases) == len(previous) == 65,
        "all cases",
    )
    check(law["laws"] == sum(t["fresh"] * 2 for t in tally.values()), "fresh distribution checks")
    CACHE.mkdir(exist_ok=True, parents=True)
    pack(DEST, reports)
    write(
        RECEIPT,
        dict(
            bindings=bound,
            outputs=sha(DEST),
            cost=book.cost(start),
            counts=tally,
            global_map=joint,
            numeric=law,
        ),
    )
    print(sha(RECEIPT), law)


def sealed(pin):
    check(sha(RECEIPT) == pin, "external closure")
    r = read(RECEIPT)
    b = r["bindings"]
    check(
        b == bind(b["native"], b["audit"], b["letters"]) and sha(DEST) == r["outputs"],
        "emission binding",
    )
    return r


if __name__ == "__main__":
    emit(*sys.argv[1:])
