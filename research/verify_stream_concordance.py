"""Independent reconstruction with original drawings, direct thresholds and blocked resampling."""

from __future__ import annotations
import sys
from collections import defaultdict, Counter
from fractions import Fraction
from time import perf_counter

import numpy as np

from radial.stream_folio import Folio, Glyph
from radial.stream_concordance import MEASURES, SCORED, FIXED, LEARNED
from research import stream_concordance_sources as src
from research.score_stream_concordance import VERDICT, GRADES, PROGRAM
from research.emit_stream_concordance import FREEZE, CAL, check
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read, write

CHECK = src.PUB / "verification.json"


def originals(part):
    if part == "test":
        earlier = src.panel.verify(src.FIRST)
        pages = load_rows(src.panel.PAGES, earlier["private"][src.panel.PAGES.name])
        with src.panel.pictures() as get:
            for p in pages:
                yield p["id"], Folio(tuple(get(i) for i in p["automatic"]))
    else:
        s = src.check(part, sha(src.REC))
        ann = {p["id"]: p for p in src.records(part, s, "annotations")}
        for meta, blob, _ in src.material.examples(src.old.INVENTORY, part):
            a = ann[meta["row"]]
            assert a["source"] == meta["source"]
            pic = src.material.open_page(blob)
            yield a["id"], Folio(tuple(Glyph.from_image(pic.crop(rect)) for rect in a["rects"]))


def operating(table, keys, mode, cfg):
    # Brute force over feasible weakest-positive candidates. All-empty wins ties.
    n = np.bincount([min(len(k["answers"]), 2) for k in keys])
    count = 0
    for arm in SCORED:
        left = []
        right = []
        group = []
        for obs in keys:
            values = table[obs["id"], mode]
            wanted = obs["ordered"]
            if values is None or None in wanted:
                continue
            good = set(wanted)
            left.append(
                max((float(p) for j, p in enumerate(values[arm]) if j not in good), default=-np.inf)
            )
            right.append(min((float(values[arm][j]) for j in good), default=np.inf))
            group.append(min(len(good), 2))
        order = np.array(group)
        l = np.array(left)
        r = np.array(right)

        def check_one(t):
            result = np.bincount(order[(t > l) & (t <= r)], minlength=3)
            return sum(Fraction(int(a), 3 * int(b)) for a, b in zip(result, n)), t

        optimum, bound = max(map(check_one, set(right) | {np.inf}))
        assert cfg["thresholds"][arm] == (None if np.isinf(bound) else bound)
        assert optimum == Fraction(cfg["dev"][arm]["utility"], cfg["dev"][arm]["scale"])
        count += len(set(right) | {np.inf})
    return count


def independently(rows, expected):
    n = len(rows)
    y = sum(a[0] for a in rows)
    v = sum(a[1] for a in rows)
    hits = sum(a[2] for a in rows)
    assert dict(
        n=n,
        expected=y,
        returned=v,
        correct=hits,
        precision=hits / v if v else None,
        recall=hits / y if y else None,
        f1=2 * hits / (v + y) if v + y else None,
        any=sum(a[1] > 0 for a in rows),
        missing=sum(not a[3] for a in rows),
        exact=sum(a[4] for a in rows),
        rate=sum(a[4] for a in rows) / n if n else None,
    ) == {k: v for k, v in expected.items() if k != "macro"}


def panels(results, raw, summary):
    count = 0
    for label, split in results.items():
        for mode, d in split.items():
            for arm, reported in d.items():
                records = [r[mode, arm] for r in raw[label]]
                independently(records, reported["all"])
                independently([v for v in records if v[0]], reported["positive"])
                parts = []
                for j, s in enumerate(src.KINDS):
                    t = [v for v in records if min(2, v[0]) == j]
                    independently(t, reported[s])
                    if t:
                        parts.append(sum(v[4] for v in t) / len(t))
                if len(parts) == 3:
                    assert abs(sum(parts) / 3 - reported["all"]["macro"]) < 1e-14
                else:
                    assert reported["all"]["macro"] is None
                count += 5
    summary["summaries"] += count


def contrasts(keys, records, decision):
    groups = defaultdict(dict)
    n = len(keys)
    cat = np.array([min(2, len(k["answers"])) for k in keys])
    for i, g in enumerate(keys):
        groups[g["group"]].setdefault(g["page"], []).append(i)
    matrix = []
    rng = np.random.Generator(np.random.PCG64(841703))
    for group in groups.values():
        positions = list(group.values())
        matrix.append(
            (positions, rng.choice(len(positions), size=(10000, len(positions)), replace=True))
        )
    counts = 0
    for mode, d in decision.items():
        for name in ("locked", "context_minus_local"):
            r = d[name]
            a, b = map(tuple, r["arms"])
            outcome = np.array([int(o[a][-1]) - int(o[b][-1]) for o in records])
            assert (
                len(outcome) == n
                and np.count_nonzero(outcome > 0) == r["gain"]
                and np.count_nonzero(outcome < 0) == r["loss"]
            )
            block = np.zeros(10000)
            point = 0
            for stratum in range(3):
                x = outcome * (cat == stratum)
                point += x.sum() / (cat == stratum).sum() / 3
                left = np.zeros(10000)
                right = np.zeros(10000)
                for pages, draw in matrix:
                    reward = np.array([x[p].sum() for p in pages])
                    size = np.array([(cat[p] == stratum).sum() for p in pages])
                    left += reward[draw].sum(1)
                    right += size[draw].sum(1)
                block += left / right / 3
            assert abs(point - r["mean"]) < 1e-14
            np.testing.assert_allclose(
                np.percentile(block, [2.5, 97.5]), r["interval"], rtol=0, atol=1e-14
            )
            counts += 1
    return counts


def audit(part, values, policies, docs, summary, grades):
    z = src.check(part, docs["source"])
    held = src.records(part, z, "keys")
    items = src.records(part, z, "queries")
    annotations = {p["id"]: p for p in src.records(part, z, "annotations")}
    pages = dict(originals(part))
    assert set(pages) == set(annotations)
    bank = src.bank(part, z)
    for number, page in pages.items():
        a = annotations[number]
        assert page.fingerprint == a["automatic_hash"]
        for g, i, s in zip(page.cells, a["automatic"], a["auto_ink"], strict=True):
            assert g.digest == s and (src.fit.planes(g) == bank[i]).all()
            summary["verified_input_glyphs"] += 1
    eye = src.Impressions.load(src.INDEX, src.PIN)
    responses = iter(load_rows(src.file(part, "emissions.jsonl.gz"), values["output"]))
    f = src.file(part, "scores.f32")
    assert sha(f) == values["file"]
    raw = np.fromfile(f, dtype="<f4")
    assert len(raw) == values["values"]
    estimates = {}
    cursor = 0
    works = {}
    allsets = defaultdict(list)
    for k, q in zip(held, items, strict=True):
        obs = next(grades)
        i = k["id"]
        assert i == q["id"] == obs["id"] and obs["part"] == part
        tgt = annotations[k["page"]]
        ref = annotations[k["other"]]
        assert k["page"] != ref["id"] and tgt["group"] == ref["group"] == k["group"] == obs["work"]
        term = ref["cells"][k["offset"]]["scalar"]
        assert term == k["term"] and term
        pos = [j for j, c in enumerate(tgt["cells"]) if c["scalar"] == term]
        assert pos == k["answers"] and not any(
            c["raw"] == term and not c["scalar"] for c in tgt["cells"]
        )
        target = [dict(tgt["relation"]).get(j) for j in pos]
        assert target == k["ordered"]
        locator = dict(ref["relation"]).get(k["offset"])
        assert q["location"] == locator
        assert q["other"] == (ref["automatic"][locator] if locator is not None else None)
        typed = eye.isolated(term)
        assert (typed is None) == (q["print"] is None)
        if typed is not None:
            assert (bank[q["print"]] == src.fit.planes(typed)).all()
        record = {}
        page = pages[k["page"]]
        for mode in src.MODES:
            rep = next(responses)
            assert rep["id"] == i and rep["mode"] == mode and rep["page"] == page.fingerprint
            available = q[mode] is not None
            fields = None
            if available:
                span = len(page) * len(SCORED)
                fields = dict(
                    zip(SCORED, raw[cursor : cursor + span].reshape(len(SCORED), len(page)), strict=True)
                )
                cursor += span
            estimates[i, mode] = fields
            for arm in MEASURES:
                stored = rep["answers"][arm]
                if not available:
                    assert stored is None
                    matches = []
                else:
                    if arm == "empty":
                        matches = []
                    elif arm == "one":
                        matches = [int(np.argmax(fields["router"]))] if len(page) else []
                    else:
                        cut = policies[mode]["thresholds"][arm]
                        matches = (
                            []
                            if cut is None
                            else [j for j, p in enumerate(fields[arm]) if float(p) >= cut]
                        )
                    assert matches == stored["positions"]
                    reply = page.take(matches)
                    assert reply.fingerprint == stored["pixels"]
                    summary["emitted_signs"] += len(reply)
                    summary["streams"] += 1
                true = sum(j in matches for j in target)
                correct = available and true == len(target) == len(matches)
                grade = obs["grades"][mode][arm]
                assert grade == dict(
                    available=available,
                    expected=len(target),
                    exact=correct,
                    detected=true,
                    returned=len(matches),
                )
                record[mode, arm] = len(target), len(matches), true, available, correct
                summary["judgments"] += 1
        seq = works.setdefault(k["group"], len(works) + 1)
        allsets["all"].append(record)
        allsets["work_" + str(seq)].append(record)
        for label, flag in dict(
            outside=k["outside"],
            alias=k["aliases"] > 1,
            supplementary=ord(term) > 65535,
            earlier=k["earlier"],
            both=typed is not None and locator is not None,
            recoverable=None not in target,
        ).items():
            if flag:
                allsets[label].append(record)
    assert cursor == len(raw) and next(responses, None) is None
    summary["visual_scores"] += cursor
    panels(docs["scores"][part], allsets, summary)
    if part == "dev":
        for mode in src.MODES:
            cfg = policies[mode]
            summary["candidate_thresholds"] += operating(estimates, held, mode, cfg)

            def optimum(names):
                return max(names, key=lambda a: docs["scores"]["dev"]["all"][mode][a]["all"]["macro"])

            assert cfg["learned"] == optimum(LEARNED) and cfg["fixed"] == optimum(FIXED)
    else:
        summary["intervals"] += contrasts(held, allsets["all"], docs["decision"])


def main(pin):
    start = perf_counter()
    cg = src.cpu()
    assert __debug__ and sha(VERDICT) == pin and not CHECK.exists()
    report = read(VERDICT)
    assert report["script"] == sha(PROGRAM) and report["freeze"] == sha(FREEZE)
    freeze = read(FREEZE)
    assert (
        sha(CAL) == freeze["calibration"] and freeze["bindings"] == check(freeze["bindings"]["fit"])[1]
    )
    assert read(CAL)["dev_scores"] == freeze["cases"]["dev"]["file"]
    report["source"] = read(src.PUB / "fit.json")["bindings"]["source"]
    summary = Counter()
    grades = iter(load_rows(GRADES, report["grades"]))
    for part in ["dev", "test"]:
        audit(part, freeze["cases"][part], read(CAL)["policy"], report, summary, grades)
        print(part, summary, flush=True)
    assert next(grades, None) is None
    checks = {}
    for m, z in report["decision"].items():
        score = report["scores"]["test"]["all"][m][z["selected"]]
        ok = (
            z["locked"]["interval"][0] > 0
            and score["all"]["macro"] >= 0.5
            and score["absent"]["any"] * 5 <= score["absent"]["n"]
            and score["positive"]["f1"] >= 0.5
        )
        assert ok == z["eligible"]
        checks[m] = ok
    write(
        CHECK,
        dict(
            source=pin,
            code=sha(__file__),
            totals=dict(summary),
            option=checks,
            cost=src.receipt(cg, start),
        ),
    )
    print(sha(CHECK), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
