"""Repaint held inputs and check every returned strip. Grade only after joint closure."""

from __future__ import annotations

from collections import Counter
from io import BytesIO
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image

from radial.stream_folio import Glyph, Folio
from research.emit_stream_inline import receipt
from research.glyph_law.inputs import bounds
from research.stream_legend import read, sha
from research.stream_exam_kit import load_rows, save_rows
from research.visual_evidence import grade as original, stats, pictures
from . import course as c, train, emit


FINAL = c.OUT / "result.json"
LEDGER = c.HOME / "judgments.jsonl.gz"
SEEDS = {"en": 20270111, "zh": 20270112}
VERSIONS = pictures.VIEWS
ARMS = emit.POLICIES


def decision(row, rules, photo, decode, marks, p, sites):
    failed = row["failure"]
    if failed is not None:
        assert failed == "width" or failed.startswith("camera/")
        assert all(k not in row for k in ("original", "working", "scores", "decisions"))
        return {k: dict(failure=failed, accepted=False, exact=False, spelled=False) for k in ARMS}
    assert row["decisions"] == emit.accept(row["scores"], rules)
    a, b = row["left"], row["right"]
    boxes = row["boxes"]
    assert 0 <= a < b <= row["detected"] and b - a == len(boxes) <= 96
    vis = decode(row["working"])
    actual = decode(row["original"])
    assert len(vis) == b - a and actual == Folio(
        tuple(Glyph.from_image(photo.crop(box)) for box in boxes)
    )
    text = original.decoder(vis.cells)
    assert text.text == row["spelling"] and list(text.holes) == row["holes"]
    found = marks.covered(boxes)
    exact = bool(found) and any(found == (set(range(i, j)) & marks.visible) for i, j in sites)
    listed = {"".join(p[i:j].split()) for i, j in sites}
    spelled = text.text is not None and "".join(text.text.split()) in listed
    return {
        k: dict(failure=None, accepted=accept, exact=exact, spelled=spelled)
        for k, accept in row["decisions"].items()
    }


def calibration(settings):
    with np.load(c.HOME / "calibration.npz", allow_pickle=False) as z:
        y, langs = z["truth"], z["language"]
        assert len(y) == 658 and set(y.tolist()) == {0, 1, 2}
        for k, rule in settings.items():
            chosen = rule["threshold"]
            # Independent grid over every attainable cut. Reject a split of a numerical tie.
            best = None
            for t in np.unique(z[k]):
                on = z[k] >= t
                value = 0.0
                count = 0
                for lang in [0, 1]:
                    active = langs == lang
                    correct = (y == 0) & active
                    actual = int((correct & on).sum())
                    if actual * 20 < 19 * int(correct.sum()):
                        break
                    count += actual
                    value += 0.25 * (
                        actual / int(((y != 2) & active).sum())
                        + ((~on) & (y == 2) & active).sum() / int(((y == 2) & active).sum())
                    )
                else:
                    best = max(best or (-1, 0, 0), (round(value, 13), count, float(t)))
            assert best is not None and abs(best[0] - rule["utility"]) < 1e-12 and chosen == best[2]


def join(seal, rules):
    previous = {"bindings": seal["bindings"]["inputs"]}
    # Join only after the new outputs and old comparator are authenticated.
    docs = original.labels(previous)
    fonts = {k: c.sources.printing.Print(k) for k in SEEDS}
    stream = iter(load_rows(emit.REPLIES / emit.FILES[1], seal["files"][emit.FILES[1]]))
    used = set()
    totals = Counter()
    with ZipFile(emit.REPLIES / emit.FILES[0]) as archive:

        def decode(h):
            payload = archive.read(h)
            assert pictures.rawsha(payload) == h
            used.add(h)
            return original.picture(payload)

        for kind, lang, v, p, source, questions in emit.legacy.source_stream(previous["bindings"]):
            clean, positions = fonts[lang].print(p)
            assert c.sources.printing.encode(clean, v) == source and len(positions) == len(p)
            marks = original.Marks(positions, clean.size)
            with Image.open(BytesIO(source)) as im:
                photo = im.convert("RGBA")
            for q in questions:
                row = next(stream)
                target = docs[q["id"]]
                sites = target["sites"]
                assert (
                    row["kind"] == kind == target["kind"]
                    and row["language"] == lang == target["language"]
                )
                assert row["id"] == q["id"] and row["view"] == v and v not in target["answers"]
                assert q["group"] == row["family"] == target["group"]
                assert row["passage"] == target["passage"] == pictures.rawsha(p.encode())
                assert row["image"] == pictures.rawsha(source) and row["question"] == pictures.rawsha(
                    q["question"].encode()
                )
                assert target["absent"] == (not sites)
                assert all(0 <= a < b <= len(p) and b - a <= 96 for a, b in sites)
                if row["failure"] == "width":
                    assert len(q["question"]) + row["detected"] > 960
                target["answers"][v] = decision(row, rules, photo, decode, marks, p, sites)
                totals[kind + "/" + lang + "/" + v] += 1
                totals["total"] += 1
                if row["failure"]:
                    totals["failures"] += 1
        assert next(stream, None) is None and used == set(archive.namelist())
        assert len(used) == seal["images"] == len(archive.namelist())
    assert dict(totals) == seal["counts"] and len(docs) == 10309
    assert all(set(r["answers"]) == set(VERSIONS) for r in docs.values())
    return list(docs.values())


def group_summary(rows):
    return dict(
        rows=len(rows),
        families=len({r["group"] for r in rows}),
        pages=len({r["passage"] for r in rows}),
        views={v: {k: stats.totals(rows, v, k) for k in ARMS} for v in VERSIONS},
    )


def paired(rows, v, groups, draws, pairs):
    def what(r, k):
        return stats.indicators(r["answers"][v][k])

    # Integer counts by family. No reselection in any bootstrap draw.
    cells = np.zeros((len(groups), 3 + 3 * len(ARMS)), dtype=np.float64)
    for r in rows:
        cell = cells[groups[r["group"]]]
        cell[int(r["absent"])] += 1
        for j, k in enumerate(ARMS):
            a = what(r, k)
            if r["absent"]:
                cell[4 + 3 * j] += int(a["declined"])
            else:
                cell[3 + 3 * j] += int(a["exact"])
    for pos, neg in pairs:
        cell = cells[groups[pos["group"]]]
        cell[2] += 1
        for j, k in enumerate(ARMS):
            cell[5 + 3 * j] += int(what(pos, k)["exact"] and what(neg, k)["declined"])
    counts = draws @ cells
    assert int(counts[0, 2]) == len(pairs)
    out = {}
    numbers = {}
    for j, k in enumerate(ARMS):
        a, b, p = counts[:, 3 + 3 * j : 6 + 3 * j].T
        utility = 0.5 * (stats.fraction(a, counts[:, 0]) + stats.fraction(b, counts[:, 1]))
        paired_success = stats.fraction(p, counts[:, 2])
        numbers[k] = dict(utility=utility, pair=paired_success)
        out[k] = dict(correct_pairs=int(p[0]), **{s: stats.interval(z) for s, z in numbers[k].items()})

    def compare(a, b):
        return {s: stats.interval(z - numbers[b][s]) for s, z in numbers[a].items()}

    return dict(
        by_policy=out,
        paired_minus={k: compare("paired", k) for k in ARMS if k != "paired"},
        unseen_minus_broad=compare("unseen", "broad"),
    )


def language(rows, lang, *, reps=10000):
    dev = [r for r in rows if r["kind"] == "dev" and r["language"] == lang]
    retention = [r for r in rows if r["kind"] == "retention" and r["language"] == lang]
    sub = [r for r in dev if not any(r["overlap"].values())]
    groups = {k: i for i, k in enumerate(sorted({r["group"] for r in dev}))}
    pairs = list(stats.pairings(dev))
    draws = stats.weights(len(groups), SEEDS[lang], reps)
    info = group_summary(dev)
    checks = group_summary(retention)
    paired_rows = {}
    gates = {}
    for v in VERSIONS:
        row = paired(dev, v, groups, draws, pairs)
        paired_rows[v] = row
        for k in ARMS:
            assert (
                abs(row["by_policy"][k]["utility"]["value"] - info["views"][v][k]["balanced_site"])
                < 1e-12
            )
        for k in ("confidence",):
            gates[v + "_utility_over_" + k] = row["paired_minus"][k]["utility"]["ci"][0] > 0
        if lang == "en":
            gates[v + "_mixed_over_confidence"] = row["paired_minus"]["confidence"]["pair"]["ci"][0] > 0
        for name, summary in (("dev", info), ("retention", checks)):
            arm = summary["views"][v]
            correct = arm["always"]["positive"]["exact"]
            gates[v + "_keep_" + name] = bool(
                correct > 0 and arm["paired"]["positive"]["exact"] * 10 >= correct * 9
            )
        gates[v + "_decline"] = info["views"][v]["paired"]["negative_choice"] >= 0.20
    return dict(
        dev=info,
        retention=checks,
        previously_unmatched=group_summary(sub),
        pairs=len(pairs),
        intervals=paired_rows,
        decisions=gates,
        seed=SEEDS[lang],
        draws=reps,
    )


def previous_projection(seal, key):
    """Reopen the signed confidence control only after both decisions have closed."""
    c.pin(c.old.OUT / "result.json", key)
    old = read(c.old.OUT / "result.json")
    assert old["freeze"] == "d2edcfc9238d12a83dc1787d8f1f5cb687f8a6638a6fa224d233b2ce18fafd5a"
    before = emit.ancestor.validate(old["freeze"])
    assert before["bindings"]["inputs"] == seal["bindings"]["inputs"]

    def rows(m, x):
        name = m.FILES[1]
        return load_rows(m.REPLIES / name, x["files"][name])

    same = number = unchanged = confidence = 0
    delta = 0.0
    for a, b in zip(rows(emit.ancestor, before), rows(emit, seal), strict=True):
        number += 1
        assert all(
            a[k] == b[k]
            for k in ("id", "image", "passage", "view", "family", "question", "language", "kind")
        )

        def visible(row):
            return {k: z for k, z in row.items() if k not in {"scores", "decisions"}}

        same += visible(a) == visible(b)
        if a["failure"] or b["failure"]:
            unchanged += a["failure"] == b["failure"]
            continue
        confidence += 1
        delta = max(delta, abs(a["scores"]["confidence"] - b["scores"]["confidence"]))
        unchanged += a["decisions"]["confidence"] == b["decisions"]["confidence"]
    assert number == 20618
    return old, dict(
        previous=key,
        requests=number,
        same_visible=same,
        confidence_checks=confidence,
        max_confidence_drift=delta,
        same_confidence_action=unchanged,
    )


def recommendation(blocks, checks, repeated):
    same = (
        checks["counts_reproduced"]
        and checks["requests"] == checks["same_confidence_action"] == checks["same_visible"]
    )
    reproducible = repeated["checks"] == repeated["same_decision"] == repeated["same_output"] == 256
    conditions = all(all(b["decisions"].values()) for b in blocks.values())

    def earns(label):
        def ok(lang, v):
            r = blocks[lang]["intervals"][v]
            z = r["paired_minus"]["unseen"] if label == "matched" else r["unseen_minus_broad"]
            return z["utility"]["ci"][0] > 0 if lang == "en" else z["utility"]["value"] >= 0

        return all(ok(lang, v) for lang in SEEDS for v in VERSIONS)

    return dict(
        compared=same,
        stable=reproducible,
        primary=conditions,
        question_exclusion=earns("unseen"),
        pairing=earns("matched"),
        recommend=same and reproducible and conditions,
    )


def grade(key, previous):
    start = perf_counter()
    root = bounds(8, False)
    if FINAL.exists() or LEDGER.exists():
        raise FileExistsError(FINAL)
    seal = emit.validate(key)
    old, checks = previous_projection(seal, previous)
    rules = read(train.TRAIN)["cutoffs"]
    calibration(rules)
    data = join(seal, rules)
    ledger = save_rows(LEDGER, data)
    assert list(load_rows(LEDGER, ledger)) == data
    blocks = {lang: language(data, lang) for lang in SEEDS}
    assert [blocks[k]["pairs"] for k in SEEDS] == [3644, 3]
    assert [blocks[k]["dev"]["rows"] for k in SEEDS] == [8238, 1047]
    checks["counts_reproduced"] = all(
        blocks[lang][group]["views"][v][k] == old["by_language"][lang][group]["views"][v][k]
        for lang in SEEDS
        for group in ("dev", "previously_unmatched", "retention")
        for v in VERSIONS
        for k in ("always", "confidence")
    )
    policy = recommendation(blocks, checks, seal["execution"]["paired"])
    ok = policy["recommend"]
    raw = emit.FILES[2]
    timing = list(load_rows(emit.REPLIES / raw, seal["files"][raw]))
    assert len(timing) == 512 and emit.summarize(timing) == seal["execution"]
    result = dict(
        freeze=key,
        private=ledger,
        by_language=blocks,
        recommend_withholding=ok,
        comparison=checks,
        gates=policy,
        code=c.codes(
            "research/visual_support/emit.py",
            c.HERE / "grade.py",
            "research/visual_evidence/stats.py",
            "research/visual_evidence/grade.py",
            "research/answer_transfer/verify.py",
        ),
        cost=receipt(root, start),
    )
    c.paths.save(FINAL, result)
    print("validated", ok, sha(FINAL), flush=True)


if __name__ == "__main__":
    grade(*sys.argv[1:])
