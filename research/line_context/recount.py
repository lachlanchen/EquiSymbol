"""Bit-vector recount and independent integer verification of operating conditions."""

from collections import Counter
from hashlib import sha256
from time import perf_counter
import struct
import sys

import numpy as np
from PIL import Image
from io import BytesIO

from equisymbol.optics import press
from radial.ilm.paper import BookInput
from radial.ilm.tokens import lexicon
from research.line_eye import sources, recount
from research.line_eye.recount import Edit, slots
from research.line_context import collect as run, compare, screens
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write

DEST = screens.PUBLIC / "recount.json"


def reference(info):
    assert info["plan"] == run.train.PLAN
    yield from recount.reference(dict(plan=recount.run.train.PLAN))
    reg = sources.enroll.authorize(sources.PAGES)
    labels = list(load_rows(sources.enroll.LABELS, reg["labels"]))
    for i, (q, text) in enumerate(screens.text_inputs()):
        assert q["reverse"] == 1
        for face in ("ming", "mono"):
            yield text, labels[i // 2]


def decide(report):
    winners = []
    d = report["decisions"]

    def by(section):
        return {k: v for k, v in report[section].items() if k.startswith("test_") and k.count("_") == 2}

    earlier = report["earlier"]
    first = by("browser")
    second = by("second")
    assert len(earlier) == len(first) == len(second) == 4
    for name in ("context", "print", "rotate", "repeat"):
        ok = True
        for split in [earlier, first, second]:
            is_old = split is earlier
            size = 512 if is_old else 256
            for k, data in split.items():
                m = data["summary"]["methods"]
                key = "record" if is_old else "title"
                score = m[name]["working"][key]
                base = m["predict"]["working"][key]
                if score < size * 3 // 4:
                    ok = False
                if split is first and k == "test_en_ming":
                    if score - base < 40 or data["paired"][name + "-predict"]["bounds"][0] <= 0:
                        ok = False
                elif split is not second and base - score > (10 if is_old else 5):
                    ok = False
        p = report["paragraph"]["methods"]
        if p[name]["working"]["compact_errors"] - p["predict"]["working"]["compact_errors"] > 666:
            ok = False
        assert ok == d["assessed"][name]["qualified"]
        if ok:
            winners.append(name)
    assert d["eligible"] == next(iter(winners), None)
    lower = {}
    for k in ("print-repeat", "context-print", "context-rotate", "context-flat"):
        lower[k] = min(
            report["second"]["test_" + language]["paired"][k]["bounds"][0] for language in ("en", "zh")
        )
    assert d["effects"] == dict(
        breadth=lower["print-repeat"] > 0,
        within_two=lower["context-flat"] > -0.02,
        occurrence=min(lower["context-print"], lower["context-rotate"]) > 0,
    )
    return dict(winners=winners, lowest=lower)


def observations(summary, manifest, observed):
    alphabet = BookInput("trained").stream(" ").cells + press().cells
    names = [lexicon().known(c) for c in alphabet]
    assert len(set(names)) == len(names) == 28534 and names[0] == " " and None not in names
    hashed = {g.digest: n for n, g in zip(names, alphabet, strict=True)}
    items = zip(
        run.roster("repeat"),
        reference(summary),
        observed,
        *(run.records(manifest, k) for k in run.METHODS),
        strict=True,
    )
    totals = Counter()
    for j, ((group, i, style, key, png), (text, entity), grade, *raws) in enumerate(items):
        assert (
            grade["index"] == i
            and grade["png"] == key
            and grade["cohort"] == group
            and grade["face"] == style
        )
        t = Edit(text)
        u = Edit("".join(text.split()))
        frame = None
        for method, row in zip(run.METHODS, raws, strict=True):
            assert row["png"] == key
            raw_decisions, adjusted = slots(totals, row)
            rectangles = [b for _, v in row.get("rectangles", []) for b in v]
            decoded = {}
            for view, seq in (("direct", raw_decisions), ("working", adjusted)):
                g = grade["answers"][method][view]
                s = []
                for pos, value in enumerate(seq):
                    if value is None:
                        if pos not in decoded:
                            if frame is None:
                                frame = Image.open(BytesIO(png)).convert("RGBA")
                            a = frame.crop(rectangles[pos])
                            key_raw = sha256(struct.pack("<II", *a.size) + a.tobytes()).hexdigest()
                            decoded[pos] = hashed.get(key_raw, None)
                        s.append(decoded[pos])
                    else:
                        s.append(names[value])
                assert len(s) == len(rectangles)
                assert g["holes"] == s.count(None)
                assert g["errors"] == t.distance(s) and g["compact_errors"] == u.distance(
                    [x for x in s if x is None or not x.isspace()]
                )
                assert g["exact"] == (list(text) == s)
                if entity:
                    assert g["visible"] == (entity["head"] in s)
                    a = row.get(view, {})
                    r = a.get("reference")
                    hit = bool(r) and s[r["left"] : r["right"]] == [entity["head"]]
                    assert hit == g["title"]
                    totals["titles"] += 1
                    if group == "earlier":
                        assert (a.get("entry") == entity["record"]) == g["record"]
                        totals["records"] += 1
                totals["readings"] += 1
        if j % 512 == 511:
            print("rebuilt", j + 1, flush=True)
    return totals


def intervals(report, rows):
    largest = 0.0
    count = 0
    for group in ("browser", "earlier", "second"):
        for key, stats in report[group].items():
            subset = [
                r
                for r in rows
                if r["cohort"] == group
                and key
                in (
                    "_".join(([r["split"]] if group != "earlier" else []) + [r["language"], r["face"]]),
                    r["split"] + "_" + r["language"],
                )
            ]
            assert len(subset) == stats["summary"]["n"]
            for row in stats["paired"].values():

                def outcome(x, arm, method):
                    if arm in x["answers"]:
                        return int(x["answers"][arm][method][row["outcome"]])
                    return int(x[arm])

                sums = Counter()
                counts = Counter()
                signs = Counter()
                for x in subset:
                    d = outcome(x, row["first"], row["view"]) - outcome(
                        x, row["second"], row["control_view"]
                    )
                    sums[x["unit"]] += d
                    counts[x["unit"]] += 1
                    signs[d] += 1
                assert (signs[1], signs[-1], signs[0]) == (row["gain"], row["loss"], row["same"])
                n = len(sums)
                assert len(set(counts.values())) == 1 and n == row["units"]
                freq = np.array([sums[i] for i in sorted(sums)], dtype=np.int16)
                rng = np.random.default_rng(8125244)
                draws = np.concatenate([freq[rng.integers(n, size=(250, n))].sum(1) for t in range(40)])
                residual = np.abs(
                    np.r_[freq.sum(), np.percentile(draws, [2.5, 97.5])] / len(subset)
                    - np.r_[row["delta"], row["bounds"]]
                )
                largest = max(largest, float(np.max(residual)))
                count += 1
    assert largest < 1e-12 and count > 100
    return dict(intervals=count, largest=largest)


def main(pin):
    start = perf_counter()
    root = cpu()
    if not __debug__ or not pin or sha(compare.REPORT) != pin or DEST.exists():
        raise ValueError("Need external result SHA and fresh target")
    info = read(compare.REPORT)
    m = run.seal(info["freeze"])
    rows = list(load_rows(compare.GRADES, info["grades"]))
    assert len(rows) == run.COUNT
    counts = observations(info, m, rows)
    assert (
        counts["readings"] == run.COUNT * 12
        and counts["titles"] == 6144 * 12
        and counts["records"] == 2048 * 12
    )
    stats = intervals(info, rows)
    selection = decide(info)
    cost = receipt(root, start)
    assert cost["seconds"] < 2700 and cost["swap_bytes"] == 0
    write(
        DEST,
        dict(
            input=pin,
            script=sha(__file__),
            counts=counts,
            paired=stats,
            decision=selection,
            source=sha(recount.__file__),
            cost=cost,
        ),
    )
    print(sha(DEST), counts, stats, cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
