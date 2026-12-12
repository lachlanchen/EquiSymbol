"""Score the complete sealed log, including detector failures and absent styles."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from io import BytesIO
from pathlib import Path
import argparse
import gzip
import json
import time
import zipfile

import cv2
import numpy as np
from PIL import Image

from radial.stream_drawing import events, resolve
from radial.stream_factor_code import Factors
from radial.stream_folio import Glyph, Folio, LIMIT, png
from radial.stream_routing import orient
from research.emit_stream_drawing import (
    FOLDS,
    CONDITIONS,
    FREEZE,
    LOG,
    PIXELS,
    REQUESTS,
    confirm,
    rows,
    picture,
)
from research.train_stream_drawing import PLAN, QUIZ, FILE, expense
from research.stream_pointer_sources import D, P, acquire, read, write, sha
from research.review_stream_pointer import reference, target, sealed
from research.stream_pointer_questions import questions

RESULT = P / "result.json"
SCORES = D / "scores.json"


def digest(data):
    return sha256(data).hexdigest()


def checked(pin):
    if not pin or sha(FREEZE) != pin:
        raise ValueError("Need external two-book release SHA")
    obj = read(FREEZE)
    if (
        tuple(obj["conditions"]) != CONDITIONS
        or obj["bindings"] != confirm(obj["fit"])
        or {p.name: sha(p) for p in (LOG, PIXELS, REQUESTS)} != obj["files"]
    ):
        raise ValueError("Damaged response release")
    roster = sealed(QUIZ)
    assert obj["panels"] == {p: roster["panels"][p]["queries"] for p in FOLDS}
    return roster


def overlap(scans):
    train = read(PLAN)
    counts = {}
    for part in ("fit", "dev"):
        f = D / (part + "-requests.jsonl")
        info = train["records"][part]
        assert sha(f) == info["sha256"]
        with f.open(encoding="utf8") as src:
            keys = Counter(json.loads(row)[0] for row in src)
        folded = {" ".join(s.casefold().split()) for s in keys}
        assert len(keys) == info["distinct"] and keys.total() == info["rows"]
        counts[part] = dict(
            exact=sum(a["text"] in keys for a in scans.values()),
            folded=sum(" ".join(a["text"].casefold().split()) in folded for a in scans.values()),
            seen_chars=len(set("".join(r["text"] for r in scans.values())) & set(info["alphabet"])),
            new_chars=len(set("".join(r["text"] for r in scans.values())) - set(info["alphabet"])),
        )
        for a in scans.values():
            a[part] = keys[a["text"]]
    return counts


def rotation(box, size, turns):
    x, y, u, v = box
    w, h = size
    for _ in range(turns):
        x, y, u, v = y, w - u, v, w - x
        w, h = h, w
    return (x, y, u, v)


def iou(a, b):
    x, y, u, v = a
    d, e, j, k = b
    common = max(0, min(u, j) - max(x, d)) * max(0, min(v, k) - max(y, e))
    return common / ((u - x) * (v - y) + (j - d) * (k - e) - common)


def pixels(page, item, bank, seen):
    plane = orient(acquire(item), page["vote"]["turns"])
    cells = []
    for row in page["raw"]:
        g = Glyph.from_image(plane.crop(row["box"]))
        assert g.digest == row["sha"]
        name = g.digest + ".png"
        blob = bank.read(name)
        with Image.open(BytesIO(blob)) as test:
            assert g == Glyph.from_image(test)
        seen.add(name)
        cells.append(g)
    folio = Folio(tuple(cells))
    assert folio.fingerprint == page["s"]
    return folio


def recount(source, page, out, arm, factor):
    ids = out["indices"]
    if out["status"] != "ok":
        assert not ids
        if source is None:
            assert out["status"] == "unavailable"
        else:
            assert arm in ("photo", "reread") and out["status"] == "empty"
        return False
    order = page["indices"]
    assert source.fingerprint == out["source"]
    assert tuple(out["program"]) == events(out["path"])
    assert tuple(ids) == resolve(out["program"], order, order[::-1] if arm == "reverse" else order)
    origin, words = source.pointers(ids)
    assert out["words"] == digest(words)
    folio, flips = source.dereference(origin, words)
    assert not any(flips) and folio == source.take(ids)
    assert len(folio) == out["count"] and folio.fingerprint == out["image"]
    # All tested drawings used the dynamic channel. Recover the local rank by
    # first occurrence of identical physical pixels, without a spelling table.
    local = {}
    picks = [local.setdefault(g.digest, len(local)) for g in folio.cells]
    assert [[i, p] for i, p in enumerate(picks)] == out["physical"]
    seq = [16384 + p for p in picks]
    wire = factor.pack(seq)
    assert out["wire"] == digest(wire) and tuple(seq) == factor.recover(wire).ids
    return True


def metric(wanted, result, admitted, matrix):
    # Match in output order, selecting the first unassigned requested box in
    # vertical order at the fixed threshold. Count repeated outputs separately.
    rest = sorted(wanted)
    rows = []
    for i in result:
        k = next((j for j in rest if matrix[i][j] >= 0.50), None)
        if k is not None:
            rest.remove(k)
        rows.append(k)
    correct = admitted and not rest and None not in rows
    exact = correct and tuple(rows) == tuple(wanted)
    common = len(wanted) - len(rest)
    bad = min(len(wanted), len(rows)) - common
    return dict(
        exact=exact,
        matching=correct,
        reordered=correct and not exact,
        missed=not admitted,
        requested=len(wanted),
        returned=len(rows),
        located=common,
        missing=max(0, len(wanted) - len(rows)),
        extra=max(0, len(rows) - len(wanted)),
        substituted=bad,
    )


def stats(items):
    c = Counter()
    n = 0
    for m in items:
        c.update(m)
        n += 1
    return dict(n=n, **c)


def time_stats(keys):
    if not keys:
        return {}
    return dict(
        n=len(keys), total=sum(keys), median=float(np.median(keys)), q95=float(np.percentile(keys, 95))
    )


def per_page(item, hits, i, row, bank, seen, scans, factor, panel):
    assert (row["id"], row["png"]) == (item["id"], item["png"])
    page = row["page"]
    labels = [v for _, v in hits]
    source = None
    matrix = []
    if page:
        source = pixels(page, item, bank, seen)
        actual = [rotation(a, item["size"], page["vote"]["turns"]) for a, _ in hits]
        matrix = [[iou(r["box"], a) for a in actual] for r in page["raw"]]
    rec = dict(
        id=item["id"],
        book=item["book"],
        ordinal=i,
        labels=labels,
        original=len(hits),
        assigned=bool(page),
        detected=len(page.get("indices", [])),
        seconds=row["seconds"],
        ocr=bool(item.get("text_rows")),
        queries=[],
    )
    for q, r in zip(questions(i), row["results"], strict=True):
        assert q["prompt"] == r["prompt"] == digest(q["question"].encode())
        scan = scans[r["prompt"]]
        assert scan["text"] == q["question"] and scan["lang"] == q["language"]
        truth = target(labels, q["labels"])
        panel.append([item["id"], q["prompt"], truth])
        entry = dict(
            lang=q["language"],
            kind=q["kind"],
            prompt=r["prompt"],
            wanted=truth,
            overlap=scan["fit"] != 0,
            photo=scan["exact"],
            arms={},
        )
        assert set(r["outputs"]) == set(CONDITIONS)
        for arm in CONDITIONS:
            out = r["outputs"][arm]
            ok = recount(source, page, out, arm, factor)
            grade = metric(truth, out["indices"], ok, matrix)
            entry["arms"][arm] = dict(
                grade=grade,
                ids=out["indices"],
                parity=out.get("parity"),
                gap=out.get("direct_max"),
                seconds=out.get("seconds"),
            )
        rec["queries"].append(entry)
    return rec


def breakdown(pages, m):
    def all_queries():
        for p in pages:
            for q in p["queries"]:
                yield p, q, q["arms"][m]

    tests = [
        ("all", lambda p, q: True),
        ("named", lambda p, q: q["kind"] != "all"),
        ("positive", lambda p, q: len(q["wanted"]) > 0),
        ("absent", lambda p, q: len(q["wanted"]) == 0),
        ("single_present", lambda p, q: q["kind"] == "single" and bool(q["wanted"])),
        ("single_absent", lambda p, q: q["kind"] == "single" and not q["wanted"]),
        ("two", lambda p, q: q["kind"] == "two"),
        ("both_present", lambda p, q: q["kind"] == "two" and len(q["wanted"]) == 2),
        ("column", lambda p, q: q["kind"] == "all"),
        ("unseen_question", lambda p, q: not q["overlap"]),
        ("prior_text", lambda p, q: p["ocr"]),
        ("no_prior_text", lambda p, q: not p["ocr"]),
        ("accurate_camera", lambda p, q: q["photo"]),
        ("other_camera", lambda p, q: not q["photo"]),
    ]
    tests.extend((z, lambda p, q, z=z: q["lang"] == z) for z in ("zh", "en"))
    tests.extend((z, lambda p, q, z=z: p["book"] == z) for z in sorted(set(p["book"] for p in pages)))
    agg = {k: stats(o["grade"] for p, q, o in all_queries() if fn(p, q)) for k, fn in tests}
    timing = time_stats([o["seconds"] for p, q, o in all_queries() if o["seconds"] is not None])
    both = changed = comparable = both_wanted = both_avail = same = parallel = paired = 0
    comparisons = {}
    for p in pages:
        rs = p["queries"]
        two = [q for q in rs if q["kind"] == "two"]
        assert len(two) == 2 and tuple(two[0]["wanted"]) == tuple(two[1]["wanted"][::-1])
        ok = all(q["arms"][m]["grade"]["exact"] for q in two)
        both += ok
        if len(two[0]["wanted"]) == 2:
            both_wanted += 1
            both_avail += ok
        singles = [q for q in rs if q["kind"] == "single"]
        for a, b in zip(singles[0::2], singles[1::2], strict=True):
            assert a["wanted"] == b["wanted"]
            parallel += 1
            same += a["arms"][m]["ids"] == b["arms"][m]["ids"]
            paired += a["arms"][m]["grade"]["exact"] and b["arms"][m]["grade"]["exact"]
        for lang in ("zh", "en"):
            for a, b in combinations([q for q in singles if q["lang"] == lang and q["wanted"]], 2):
                assert a["wanted"] != b["wanted"]
                comparable += 1
                changed += a["arms"][m]["ids"] != b["arms"][m]["ids"]
    for subset in ("named", "all"):
        queries = [(q, o) for p, q, o in all_queries() if subset == "all" or q["kind"] != "all"]

        def vs(q, o):
            return int(q["arms"]["ink"]["grade"]["exact"]) - int(o["grade"]["exact"])

        comparisons[subset] = dict(
            n=len(queries),
            ink_gain=sum(vs(q, o) > 0 for q, o in queries),
            ink_loss=sum(vs(q, o) < 0 for q, o in queries),
            same_return=sum(q["arms"]["ink"]["ids"] == o["ids"] for q, o in queries),
        )
    return dict(
        metrics=agg,
        select_seconds=timing,
        switch=dict(
            pairs=comparable,
            changed=changed,
            ordered_both=both,
            pages=len(pages),
            two_targets=both_wanted,
            two_targets_both=both_avail,
            bilingual_singles=parallel,
            bilingual_same_return=same,
            bilingual_both=paired,
        ),
        equal_direct_frame=sum(o["parity"] is True for p, q, o in all_queries()),
        parity_checks=sum(o["parity"] is not None for p, q, o in all_queries()),
        max_gap=max((o["gap"] or 0.0) for p, q, o in all_queries()),
        ink=comparisons,
    )


def bootstrap(pages):
    # One pooled, stratified draw shared by all contrasts.
    clusters = defaultdict(list)
    results = []
    for i, p in enumerate(pages):
        clusters[p["book"]].append(i)
        named = [q for q in p["queries"] if q["kind"] != "all"]
        assert len(named) == 18
        results.append([sum(q["arms"][m]["grade"]["exact"] for q in named) for m in CONDITIONS])
    rng = np.random.Generator(np.random.PCG64(320521))
    ids = np.concatenate([rng.choice(g, (10000, len(g))) for _, g in sorted(clusters.items())], 1)
    values = np.asarray(results, np.int16)
    values = values[:, 0:1] - values
    n = 18 * len(pages)
    diffs = values[ids].sum(1) / n
    out = {}
    for j, m in enumerate(CONDITIONS[1:], 1):
        lo, hi = np.quantile(diffs[:, j], [0.025, 0.975])
        out[m] = dict(ink_minus=float(values[:, j].sum() / n), lower=float(lo), upper=float(hi))
    return out


def summary(pages):
    return dict(
        pages=len(pages),
        admitted=sum(p["assigned"] for p in pages),
        elapsed=time_stats([p["seconds"] for p in pages]),
        reference_shapes=sum(p["original"] for p in pages),
        selected_column_shapes=sum(p["detected"] for p in pages),
        arms={k: breakdown(pages, k) for k in CONDITIONS},
        named=bootstrap(pages),
    )


def adopt(result):
    a = result["arms"]["ink"]["metrics"]
    pos = a["positive"]
    neg = a["absent"]
    return dict(
        positive=10 * pos["exact"] > 7 * pos["n"],
        absent=neg["n"] < 20 or 10 * neg["exact"] >= 7 * neg["n"],
        above_shift=result["named"]["shift"]["lower"] > 0,
        above_ordinal=result["named"]["ordinal"]["lower"] > 0,
        exact_pixels=True,
    )


def run(pin):
    t, c = time.perf_counter(), time.process_time()
    if RESULT.exists() or SCORES.exists() or not __debug__:
        raise ValueError("Use one checked grading pass")
    cv2.setNumThreads(1)
    roster = checked(pin)
    code = Factors(16384 + LIMIT)
    scans = read(REQUESTS)
    overlap_info = overlap(scans)
    assert len(scans) == roster["unique_prompts"]
    for h, s in scans.items():
        assert h == digest(s["text"].encode()) and s["scan"] == digest(
            png(picture(s["text"], s["lang"]))
        )
        assert s["exact"] == (s["text"] == s["reading"])
    languages = {}
    for lang in ("en", "zh"):
        data = [s for s in scans.values() if s["lang"] == lang]
        languages[lang] = dict(
            n=len(data),
            correct=sum(s["exact"] for s in data),
            segments=sum(s["segments"] for s in data),
            letters=sum(len(s["text"]) for s in data),
            typed=time_stats([s["seconds"] for s in data]),
            camera=time_stats([s["photo_s"] for s in data]),
        )
    reports = {}
    scores = {}
    seen = set()
    with gzip.open(LOG, "rt", encoding="utf8") as rec, zipfile.ZipFile(PIXELS) as bank:
        for part in FOLDS:
            pages = []
            panel = []
            for i, (item, (r, hits)) in enumerate(zip(rows(part), reference(part), strict=True)):
                row = json.loads(next(rec))
                assert row["part"] == part and item["id"] == r["id"] and item["png"] == r["png"]
                pages.append(per_page(r, hits, i, row, bank, seen, scans, code, panel))
            assert len(pages) == roster["panels"][part]["pages"]
            assert (
                digest(json.dumps(panel, separators=(",", ":")).encode())
                == roster["panels"][part]["selection"]
            )
            scores[part] = pages
            a = reports[part] = summary(pages)
            print(
                part,
                a["admitted"],
                [(k, d["metrics"]["named"]["exact"]) for k, d in a["arms"].items()],
                flush=True,
            )
        assert (
            next(rec, None) is None
            and len(seen) == len(bank.namelist())
            and seen == set(bank.namelist())
        )
        assert len(seen) == read(FREEZE)["pictures"]
    assert roster == checked(pin)
    gate = adopt(reports["quiz"])
    write(SCORES, scores)
    write(
        RESULT,
        dict(
            bindings={
                str(p): sha(p)
                for p in (
                    Path("research/grade_stream_drawing.py"),
                    Path("research/review_stream_pointer.py"),
                    FREEZE,
                    FILE,
                    P / "questions.json",
                )
            },
            scored=sha(SCORES),
            cost=expense(t, c),
            answers=read(FREEZE)["panels"],
            overlap=overlap_info,
            unique=len(scans),
            languages=languages,
            splits=reports,
            original_images=len(seen),
            checks=gate,
            passed=all(gate.values()),
        ),
    )
    print("Grade", sha(RESULT), gate)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("freeze")
    run(p.parse_args().freeze)
