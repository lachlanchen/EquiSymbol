"""Independent dense-score, same-line law, source and pixel recount prior to scoring."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import fitz
import numpy as np
from numcodecs import blosc

from research import emit_ilm_pairs as freeze, ilm_pair_pages as data
from research.ilm_biography_data import check, read, write, sha, unpack
from radial.stream_folio import Folio, Glyph

FINAL = freeze.HOME / "verified.json"


def partition(lines):
    check(len(lines) and np.all(lines[1:] >= lines[:-1]) and min(lines) >= 0, "monotone")
    rows = np.r_[0, np.flatnonzero(lines[1:] != lines[:-1]) + 1, len(lines)]
    n = len(lines)
    starts = 32 * rows
    lengths = np.repeat(rows[1:], np.diff(rows)) - np.arange(n)
    valid = np.r_[(np.arange(32) < lengths[:, None]).ravel(), True]
    return starts, valid


def best(scores, starts, lines, good, options, counts, errors):
    """Start from all finite interval potentials, before applying the bonus.

    A best pair occurs among the two individual maxima or among the pairs
    of maxima of one common line. Ties use the two flat addresses.
    """
    check(scores.shape == (2, len(good)) and good[-1], "shape")
    null = len(good) - 1
    check(
        np.array_equal(np.isfinite(scores), np.broadcast_to(good, scores.shape))
        and not np.isnan(scores).any()
        and not np.isposinf(scores).any(),
        "legal support",
    )
    counts["finite"] += int(good.sum()) * 2
    counts["invalid"] += int((~good).sum()) * 2
    high = np.maximum.reduceat(scores, starts, axis=1)
    a, b = np.argmax(scores, axis=1)
    loose = (int(a), int(b))
    separate = float(scores[0, a]) + float(scores[1, b])
    joint = high.astype(np.float64).sum(axis=0)
    # All intervals of an earlier line precede all intervals of a later one.
    j = int(np.argmax(joint))
    start, end = starts[j], (starts[j + 1] if j + 1 < len(starts) else null + 1)
    shared = tuple(map(int, start + scores[:, start:end].argmax(axis=1)))
    base = np.exp(scores.astype(np.float64) - scores.max(axis=1, keepdims=True))
    base /= base.sum(axis=1, keepdims=True)
    rows = np.add.reduceat(base, starts, axis=1)
    common = float(rows[0] @ rows[1])
    for mode in data.MODES:
        factor = len(starts) if mode == "grouped" else 1
        bonus = float(np.log(factor))
        aligned = float(joint[j] + bonus)
        true = max(separate, aligned)
        winner = min(pos for v, pos in ((separate, loose), (aligned, shared)) if v == true)
        rec = options[mode]
        check(
            len(rec["positions"]) == 2 and rec["stop"] == "complete" and rec["factor"] == factor, "law"
        )
        first, second = sent = tuple(null if p == -2 else p for p in rec["positions"])
        check(all(0 <= z <= null and good[z] for z in sent), "valid address")
        f1, f2 = np.searchsorted(starts, sent, side="right") - 1
        z = float(scores[0, first]) + float(scores[1, second]) + (bonus if f1 == f2 else 0)
        if winner != sent:
            counts["different_64bit"] += 1
            # Independent reconstruction at the precision of the emitted distribution.
            v = np.float32(np.float32(joint[j]) + np.float32(bonus))
            u = np.float32(separate)
            fp = min(pos for w, pos in ((u, loose), (v, shared)) if w == max(u, v))
            check(fp == sent and abs(z - true) < 2e-5, "independent address differs")
        correction = 1 + (factor - 1) * common
        marginal = (
            base[0, first] * (1 + (factor - 1) * rows[1, f1]) / correction,
            base[1, second] * (1 + (factor - 1) * rows[0, f2]) / correction,
        )
        absence = [base[k, -1] * (1 + (factor - 1) * rows[1 - k, -1]) / correction for k in range(2)]
        logp = (
            z - float(np.logaddexp.reduce(scores.astype(np.float64), axis=1).sum()) - np.log(correction)
        )
        for key, want in (
            ("log_probability", logp),
            ("joint", z),
            ("probabilities", marginal),
            ("absence", absence),
            ("logits", scores[np.arange(2), sent]),
        ):
            delta = float(np.max(np.abs(np.asarray(want, dtype=np.float64) - rec[key])))
            errors[key] = max(errors[key], delta)
            check(delta < 3.0e-4, "numerical drift " + key)
        counts["solutions"] += 1


def output_pixels(address, examples, photo, boxes, lines, counters):
    for index, z in examples.items():
        i, j = divmod(int(index), 32)
        cohort = boxes[i : i + j + 1]
        check(len(cohort) == j + 1 == z["length"] and lines[i] == lines[i + j], "address")
        raw = []
        for h in z["frames"]:
            file = freeze.OUTPUT / "pixels" / (h + ".png")
            check(sha(file) == h, "PNG changed")
            raw.append(file.read_bytes())
        original = Folio.join(raw)
        expected = Folio(tuple(Glyph.from_image(photo.crop(tuple(map(int, b)))) for b in cohort))
        check(original == expected and original.fingerprint == z["visual"], "image reuse")
        counters["original_ink"] += len(cohort)
        counters["intervals"] += 1
    check(set(map(int, examples)) == address, "unused or missing picture")


def audit(source, page, record, doc, press, counts, errors):
    i = source["page"]
    check(i == page["page"] == record["page"] and source["group"] == page["group"], "page")
    labels, requests, lengths, _ = data.prompts(press, source["cases"])
    check(labels == page["queries"] and [c["id"] for c in source["cases"]] == page["subjects"], "roster")
    photo = data.optics.original(doc[i - 1]).convert("RGBA")
    check(sha256(photo.tobytes()).hexdigest() == page["photo"], "photo")
    ids = list(dict.fromkeys(v["query"] for v in labels))
    answer = record["answers"]
    check(
        list(answer) == ids and all(tuple(a) == freeze.CLASSES for a in answer.values()), "decode keys"
    )
    counts.update(pages=1, logical=len(labels), physical=len(ids))
    if not page["n"]:
        check(
            all(x == {"stop": "camera"} for group in answer.values() for x in group.values()), "camera"
        )
        check(not record["cells"] and not record["scores"], "skipped page")
        counts["failures"] += len(labels)
        return
    item, boxes = data.stored(i, page["file"], training=False)
    check(
        np.array_equal(item.prompts, requests) and np.array_equal(item.sizes, lengths),
        "question bindings",
    )
    x, h = data.field(photo, boxes, item.lines)
    check(np.array_equal(x, item.page) and page["source"] == h and len(x) == page["n"], "optical input")
    starts, valid = partition(item.lines)
    for mode in data.MODES:
        file = freeze.scores(i, mode)
        check(sha(file) == record["scores"][mode], "potentials")
        j = 0
        with file.open("rb") as stream:
            while j < len(ids):
                width = min(len(ids) - j, 8, max(1, 32768 // len(x)))
                raw = freeze.get_array(stream, (width, 2, len(valid)))
                for v in raw:
                    select = {k: answer[ids[j]][mode + "/" + k] for k in data.MODES}
                    best(v, starts, item.lines, valid, select, counts, errors)
                    j += 1
            check(stream.read(1) == b"", "unread potentials")
    used = {a for d in answer.values() for pair in d.values() for a in pair["positions"] if a >= 0}
    output_pixels(used, record["cells"], photo, boxes, item.lines, counts)


def run(pin):
    t = data.optics.begin()
    check(not FINAL.exists(), "reuse receipt")
    cfg = freeze.verified(pin)
    blosc.set_nthreads(1)
    press = data.Press()
    all_counts = {}
    errors = Counter()
    with fitz.open(data.source.BOOK) as doc:
        for split in freeze.VIEWS:
            receipt, stream = data.load(cfg["config"]["streams"], split)
            queries = data.source.inputs(receipt["config"]["data"], split)
            ledger = unpack(freeze.path(split))
            counts = Counter()
            for n, (row, page, reply) in enumerate(zip(queries, stream, ledger, strict=True), 1):
                audit(row, page, reply, doc, press, counts, errors)
                if n % 20 == 0:
                    print(split, n, counts["finite"], errors["probabilities"], flush=True)
            pub = cfg["counts"][split]
            check(
                all(
                    pub.get(k, 0) == counts[k]
                    for k in ("physical", "logical", "pages", "failures", "intervals")
                ),
                "prior tallies",
            )
            check(counts["finite"] + counts["invalid"] == pub["scores"], "all scores")
            all_counts[split] = counts
    check(cfg == freeze.verified(pin), "source release")
    write(
        FINAL,
        dict(
            freeze=pin,
            code=sha(Path(__file__)),
            counts=all_counts,
            maximum=errors,
            cost=data.optics.cost(t),
        ),
    )
    print(sha(FINAL), all_counts, errors)


def verified(pin, proof):
    check(sha(FINAL) == proof, "verification bound")
    x = read(FINAL)
    check(x["freeze"] == pin and x["code"] == sha(Path(__file__)), "complete independent audit")
    return freeze.verified(pin)


if __name__ == "__main__":
    run(*sys.argv[1:])
