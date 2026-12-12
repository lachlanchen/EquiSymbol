"""Sealed book-level comparison of automatic visual-word placement."""

from __future__ import annotations
from collections import defaultdict
import sys
import time
import numpy as np
from radial.stream_folio import Folio, Glyph
from radial.stream_exchange import dumps, loads
from research.grade_stream_inline import next_page, summary, grade, dev_recount, records as history
from research.stream_inline_material import source_data, digest
from research.stream_print_material import RECORD, SRC, INFO
from research.stream_mixed_material import language
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write
from research.emit_stream_print import (
    SEAL,
    SELECT,
    FILE,
    LOCAL,
    PUBLIC,
    ARMS,
    BASELINE,
    COHORTS,
    SOURCE,
    BOOKS,
    REGISTERED,
    CN,
    bind,
    sources,
    cpu,
    receipt,
)

DRAWS = 10000
SEED = 20261227
RESULT = PUBLIC / "result.json"
METHODS = ("check", "baseline", "next")


def authorization(pin):
    if not pin or sha(SEAL) != pin:
        raise ValueError("external output digest needed")
    seal = read(SEAL)
    if (
        seal["bindings"] != bind()
        or seal["study"] != REGISTERED
        or seal["old"] != BASELINE
        or seal["fit"] != sha(FILE)
        or seal["selection"] != sha(SELECT)
        or seal["comparison"] != BOOKS
        or sha(INFO) != BOOKS
        or sha(PUBLIC.parent / "freeze.json") != BASELINE
    ):
        raise ValueError("changed models or observers")
    expected = {name + ".jsonl.gz" for name in ("dev", *COHORTS)}
    if set(seal["files"]) != expected or not all(sha(LOCAL / k) == v for k, v in seal["files"].items()):
        raise ValueError("partial release")
    meta = source_data(SOURCE)
    if sha(RECORD) != read(INFO)["reference_file"] or not all(
        sha(CN / k) == v for k, v in meta["files"].items()
    ):
        raise ValueError("altered page references")
    for key, book in read(INFO)["books"].items():
        if not sha(SRC / (key + "-h.htm")) == book["html"] or any(
            sha(SRC / key / k) != h for k, h in book["files"].items()
        ):
            raise ValueError("original print archive changed")
    if sha(LOCAL / "inserts.json") != read(FILE)["file"]["insertions"]:
        raise ValueError("cannot check exposure")
    return seal, meta


def verify(joint, pic, obj, thresh):
    cells = []
    for m in obj["marks"]:
        a, b, c, d = m["box"]
        assert 0 <= a < c <= pic.width and 0 <= b < d <= pic.height and thresh <= m["probability"] <= 1
        cell = Glyph.from_image(pic.crop((a, b, c, d)))
        assert m["rgba"] == cell.digest
        cells.append(cell)
    saved = Folio(tuple(cells))
    assert saved.fingerprint == obj["pixels"]
    if cells:
        wire = dumps(joint.encode(saved))
        assert digest(wire) == obj["tape"]
        actual = joint.read(loads(wire, joint))
        assert len(actual.addresses) == obj["steps"] and actual.cells == saved
    else:
        assert obj["tape"] is None and obj["steps"] == 0


def evaluate(rows, seed):
    results = {k: summary(rows, k) for k in METHODS}
    keys = sorted(set(r["group"] for r in rows))
    hits = np.zeros((len(keys), len(METHODS)), dtype="i8")
    terms = np.zeros_like(hits)
    for r in rows:
        j = keys.index(r["group"])
        for i, k in enumerate(METHODS):
            a = r["arms"][k]
            hits[j, i] += 2 * a["tp"]
            terms[j, i] += a["pred"] + r["total"]
    picks = np.random.Generator(np.random.PCG64(seed)).integers(len(keys), size=(DRAWS, len(keys)))
    values = hits[picks].sum(1) / terms[picks].sum(1)

    def band(a):
        return np.percentile(a, (2.5, 97.5)).tolist()

    estimates = {k: band(values[:, 0] - values[:, i]) for i, k in enumerate(METHODS) if i}
    return dict(
        arms=results,
        groups=len(keys),
        seed=seed,
        draws=DRAWS,
        interval={k: band(values[:, i]) for i, k in enumerate(METHODS)},
        paired=estimates,
    )


def compare(joint, cohort, sealed, gold):
    key = cohort + ".jsonl.gz"
    answers = load_rows(LOCAL / key, sealed["files"][key])
    modes = defaultdict(list)
    for g, r in zip(gold, answers, strict=True):
        assert g["source"] == r["source"] and g["id"] == r["id"] and set(r["arms"]) == set(ARMS)
        if cohort == "fresh":
            g.update(split="fresh", view="works", group=g["book"])
        else:
            base = g.pop("response")["arms"]["paragraph"]
            assert sorted((q["box"], q["rgba"]) for q in base) == sorted(
                (q["box"], q["rgba"]) for q in r["arms"]["baseline"]["marks"]
            )
        g["saved"] = r
        g["response"] = dict(arms=dict(paragraph=r["arms"]["check"]["marks"]), detail={})
        modes[g["split"] + "." + g["view"]].append(g)
    rotation = {}
    for name, rows in modes.items():
        if cohort == "fresh":
            # One global order for this panel, with exchanges across books.
            for r in rows:
                r["pair"] = r["id"] // 2
        rotation.update(next_page(rows))
    out = defaultdict(list)
    for (addr, pic), g in zip(sources(cohort), gold, strict=True):
        assert addr["source"] == g["source"] and addr["id"] == g["id"]
        donor = rotation[g["id"]]
        q = gold[donor["dataset_id"]]
        assert q["group"] != g["group"] and bool(q["gold"]) == bool(g["gold"])
        if cohort == "fresh" and {a["raster"] for a in g["drawings"]} & {
            b["raster"] for b in q["drawings"]
        }:
            raise ValueError("repeated exchange image")
        for arm, obj in g["saved"]["arms"].items():
            verify(joint, pic, obj, sealed["thresholds"][arm])
        g["response"]["arms"] = {s: a["marks"] for s, a in g["saved"]["arms"].items()}
        row = grade(g, pic, donor)
        out[g["split"] + "." + g["view"]].append(row)
    return out


def main(pin):
    if RESULT.exists():
        raise FileExistsError(RESULT)
    t = time.perf_counter()
    cg = cpu()
    seal, meta = authorization(pin)
    dev = read(CN / "calibration.json")
    for g, r in zip(dev, load_rows(LOCAL / "dev.jsonl.gz", seal["files"]["dev.jsonl.gz"]), strict=True):
        assert g["source"] == r["source"] and g["id"] == r["id"]
        g["response"] = r
    threshold = dev_recount(dev, "check")
    assert (
        threshold == read(SELECT)["threshold"] and threshold["threshold"] == seal["thresholds"]["check"]
    )
    _, joint = language()
    reference = read(RECORD)
    fit = set(read(LOCAL / "inserts.json"))
    shared = len(fit & {d[k] for r in reference for d in r["drawings"] for k in ("placed", "raster")})
    compare_pg = compare(joint, "fresh", seal, reference)
    repeated = compare(joint, "repeat", seal, history(meta, "evaluation"))
    pg = compare_pg["fresh.works"]
    books = {
        k: {a: summary([r for r in pg if r["group"] == k], a) for a in METHODS}
        for k in sorted({r["group"] for r in pg})
    }
    results = {
        k: evaluate(v, SEED if k.startswith("fresh") else 20261225)
        for k, v in dict(**compare_pg, **repeated).items()
    }
    fresh = results["fresh.works"]
    a = fresh["arms"]["check"]
    gates = dict(
        eligibility=a["positive"] >= 15 and fresh["groups"] >= 5 and a["truth"] >= 32,
        disjoint=shared == 0,
        minimum=a["f1"] >= 0.8,
        negatives=10 * a["marked_negative"] <= a["negative"],
        better=fresh["paired"]["baseline"][0] > 0,
        exchange=fresh["paired"]["next"][0] > 0,
        lossless=True,
    )
    saved = save_rows(
        LOCAL / "decisions.jsonl.gz",
        [r for h in (compare_pg, repeated) for rows in h.values() for r in rows],
    )
    report = dict(
        frozen=pin,
        scorer=sha(__file__),
        definition=sha("research/grade_stream_inline.py"),
        joined=saved,
        roster=BOOKS,
        dev=threshold,
        seen=shared,
        books=books,
        scores=results,
        checks=gates,
        accepted=all(gates.values()),
        cost=receipt(cg, t),
    )
    write(RESULT, report)
    print("result", sha(RESULT), gates, flush=True)
    for tag, p in results.items():
        print(
            tag,
            *((a["tp"], a["fp"], a["marked_negative"], round(a["f1"], 4)) for a in p["arms"].values()),
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1])
