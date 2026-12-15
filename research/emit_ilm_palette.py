"""Record all arms on all pages. Only identical complete batch requests can be reused."""

from collections import Counter
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import fitz
import numpy as np

from radial.ilm import palette, ink
from radial.stream_folio import Folio
from research import ilm_palette_inputs as enrolled
from research.fit_ilm_palette import authenticated
from research.ilm_palette_inputs import HOME, CACHE, MODEL, FACES, PARENTS, MODES
from research import emit_book_point as book
from research.emit_book_point import sha, unpack, pack, check, write, read, digest

FREEZE = HOME / "freeze.json"
EMISSIONS = CACHE / "requests.jsonl.gz"


def bind(source):
    inputs = enrolled.verified(source)
    files = {
        str(p): sha(p)
        for p in map(
            Path,
            (
                "research/emit_ilm_palette.py",
                "radial/ilm/address.py",
                "radial/ilm/point.py",
                "radial/ilm/ink.py",
                "radial/stream_scroll.py",
            ),
        )
    }
    return dict(inputs=source, parents=inputs["bindings"]["readers"], files=files)


def sealed(pin):
    check(sha(FREEZE) == pin, "terminal commitment")
    r = read(FREEZE)
    check(
        r["bindings"] == bind(r["bindings"]["inputs"]) and sha(EMISSIONS) == r["outputs"],
        "joint verification",
    )
    check(
        r["readers"] == list(PARENTS) and r["faces"] == list(FACES) and r["methods"] == list(MODES),
        "complete conditions",
    )
    check(
        sum(d["requests"] for d in r["counts"].values())
        == 1146 * len(FACES) * len(MODES) * len(PARENTS),
        "all emissions",
    )
    return r


def feature_views(archive, queries, face, adapter, w):
    raw = np.zeros((len(queries), ink.MAX_KEY, ink.SIZE), dtype=np.uint8)
    lengths = np.asarray([q["length"] for q in queries], dtype=np.int32)
    for i, (q, n) in enumerate(zip(queries, lengths, strict=True)):
        expected = q["images"][face]
        picture = archive.read(expected["ink"] + ".png")
        field = Folio.read(picture)
        check(
            digest(picture) == expected["frame"]
            and field.fingerprint == expected["ink"]
            and len(field) == n,
            "original question image",
        )
        v = ink.key(field.cells)
        check(digest(v.tobytes()) == expected["measure"], "original measurement")
        raw[i, :n] = v
    detail = Counter()
    actual = raw[np.arange(ink.MAX_KEY)[None] < lengths[:, None]]
    full = palette.project(actual, w)
    live = adapter.indices(actual)
    check(np.all(live >= 0), "blank question glyph")
    detail.update(marks=len(actual), anti_alias=int((full != live).sum()))
    views = {}
    for tag in MODES:
        t = perf_counter()
        views[tag] = adapter.transform(raw, tag)
        detail[tag + "_time"] = perf_counter() - t
        if face == "ordinary":
            check(np.array_equal(views[tag], raw), "changed ordinary")
    return views, lengths, detail


def record(answers, classes, tape, boxes, lines):
    output = []
    for r in answers:
        parts = []
        for idx in r["index"]:
            if idx not in classes:
                classes[idx] = book.crop(tape, boxes, lines, idx)
            parts.append(classes[idx])
        output.append({**r, "parts": parts})
    return output


def process(doc, page, row, enroll, archive, nets, adapter, w, stats):
    start = perf_counter()
    leaf = page["pdf_page"]
    check(
        page["source"] == row["source"] == enroll["source"] and enroll["page"] == row["page"] == leaf,
        "source",
    )
    # Reuse the authenticated camera output, checking physical cells against
    # the unmarked photograph from which its coordinates were obtained.
    im = book.render(doc[leaf - 1], page).convert("RGBA")
    with np.load(book.plan.data_path(row)) as arrays:
        x, lines, boxes = arrays["phase"], arrays["phase_lines"], arrays["phase_boxes"]
    tape, xp, lp, bp = ink.features(book.scan_image(im))
    check(
        np.array_equal(x, xp) and np.array_equal(lines, lp) and np.array_equal(boxes, bp),
        "page geometry",
    )
    check(tape.fingerprint == row["visual"]["phase"], "original page hash")
    stats["source_s"] += perf_counter() - start
    queries = enroll["queries"]
    actual = []
    complete = {}
    parts = {}
    detail = {}
    check(FACES[0] == "ordinary" and MODES[0] == "raw", "canonical order")
    canonical = None
    for face in FACES:
        views, lens, scores = feature_views(archive, queries, face, adapter, w)
        expect = int(sum(lens))
        check(expect == scores["marks"], "all positions")
        detail[face] = scores
        for tag, marks in views.items():
            if tag != "raw":
                scores[tag + "_changed_questions"] = int(
                    np.any(views["raw"] != marks, axis=(1, 2)).sum()
                )
                scores[tag + "_changed_marks"] = int(np.any(views["raw"] != marks, axis=2).sum())
                scores[tag + "_canonical"] = int(np.all(canonical == marks, axis=(1, 2)).sum())
            if face == "ordinary" and tag == "raw":
                canonical = marks
            for parent, net in nets.items():
                for j in range(0, len(queries), 4):
                    q, ql = marks[j : j + 4], lens[j : j + 4]
                    # Cache lifetime is a single page. No sharing across models.
                    key = (parent, ql.tobytes(), q.tobytes())
                    if key not in complete:
                        times = []
                        answers = book.model_outputs(net, x, lines, q, ql, False, times)
                        stats["inference_s"] += sum(times)
                        stats["fresh"] += len(q)
                        complete[key] = (len(actual), record(answers, parts, tape, boxes, lines))
                    else:
                        stats["reused"] += len(q)
                    ref, batch = complete[key]
                    actual.append(
                        dict(
                            face=face,
                            mode=tag,
                            parent=parent,
                            start=j,
                            reuse=ref,
                            inputs=digest(key[1] + key[2]),
                            replies=batch,
                        )
                    )
                    stats["requests"] += len(q)
    stats["pages"] += 1
    return dict(page=leaf, split=row["part"], page_sha=tape.fingerprint, marks=detail, batches=actual)


def restore(readers):
    return {
        m: book.address.Reader.load(MODEL.parent.parent / (m + ".safetensors"), readers[m]).model
        for m in PARENTS
    }


def main(source):
    start = book.begin()
    check(not FREEZE.exists() and not EMISSIONS.exists(), "preserve existing release")
    bindings = bind(source)
    t = perf_counter()
    adapter, w = authenticated(read(enrolled.PREPARE)["bindings"]["fit"])
    nets = restore(bindings["parents"])
    restore_s = perf_counter() - t
    all_keys = list(unpack(enrolled.ROWS))
    counts = {}
    reports = []
    with fitz.open(book.AYTO) as doc, ZipFile(enrolled.IMAGES) as archive:
        for label in book.COHORT:
            stats = Counter()
            counts[label] = stats
            pages = book.roster(sha(book.PREPARE), label)
            keys = [a for a in all_keys if a["split"] == label]
            for page, row, info in zip(pages, enrolled.inputs(label), keys, strict=True):
                t = perf_counter()
                report = process(doc, page, row, info, archive, nets, adapter, w, stats)
                reports.append(report)
                print(
                    label,
                    len(reports),
                    stats["requests"],
                    stats["fresh"],
                    round(perf_counter() - t, 3),
                    flush=True,
                )
    check(
        sum(c["requests"] for c in counts.values()) == 1146 * len(FACES) * len(PARENTS) * len(MODES)
        and len(reports) == len(all_keys) == 65,
        "full coverage",
    )
    pack(EMISSIONS, reports)
    write(
        FREEZE,
        dict(
            bindings=bindings,
            readers=list(PARENTS),
            faces=list(FACES),
            methods=list(MODES),
            counts=counts,
            restore_s=restore_s,
            outputs=sha(EMISSIONS),
            cost=book.cost(start),
        ),
    )
    print(sha(FREEZE), counts)


if __name__ == "__main__":
    main(*sys.argv[1:])
