"""Measure locations in original pixels after both held cohorts and all roles are closed."""

from __future__ import annotations
from collections import Counter
import sys

import fitz
import numpy as np

from radial.ilm import ink
from research import emit_book_point as production, ilm_book_training as plan
from research.check_book_point import validated
from research.ilm_book_addresses import (
    HOME,
    CACHE,
    AYTO,
    PREPARE,
    sha,
    read,
    write,
    unpack,
    pack,
    commit,
    check,
    index,
)

RESULT = HOME / "result.json"
TABLE = HOME / "pagecounts.jsonl.gz"
PRIVATE = CACHE / "measurements.jsonl.gz"
DRAWS = 10000
SEED = 20261229
SLOTS = ("heading", "date")
METRICS = (
    "heading",
    "date",
    "joint",
    "heading_cells",
    "date_cells",
    "both_cells",
    "both_returned",
    "negative",
    "negative_heading",
    "negative_date",
    "switched",
    "exchange",
    "exchange_wrong",
    "exchange_pair",
)
ARMS = production.METHODS
CONTRASTS = (
    ("predict", "fixed"),
    ("fixed", "learned"),
    ("predict", "learned"),
    ("predict", "predict-blind"),
    ("fixed", "fixed-blind"),
    ("learned", "learned-blind"),
    ("predict", "raw"),
    ("predict", "ocr"),
    ("fixed", "ocr"),
    ("learned", "ocr"),
)


def references(split, sources, doc):
    data = read(PREPARE)
    path = CACHE / (split + ".references.jsonl.gz")
    check(data["private"][path.name] == sha(path), "all original addresses")
    records = list(unpack(path))
    check(len(records) == len(sources), "reference count")
    for row, public in zip(records, sources, strict=True):
        leaf = public["page"]
        check(
            leaf == row["pdf_page"] and row["part"] == split and row["source"] == public["source"],
            "page reference",
        )
        printed = index(row, doc[leaf - 1])
        original = {r["id"]: r for r in printed}
        check(len(row["entries"]) == len(public["cases"]) == len(original), "address setup")
        for item, ask in zip(row["entries"], public["cases"], strict=True):
            k = item["id"]
            check(k == ask["id"] and item["next"] == ask["donor"], "original question")
            check(
                commit(dict(original[k], next=item["next"])) == commit(item),
                "original editorial addresses",
            )
    return records


def matches(a, b):
    """Elementwise overlap test. The bottom and right edges of a pixel box are open."""
    x, y, r, d = a
    left, t, u, v = b
    overlap_x = np.minimum(r, u) - np.maximum(x, left)
    overlap_y = np.maximum(0, np.minimum(d, v) - np.maximum(y, t))
    good_x = 2 * overlap_x >= np.maximum(r, u) - np.minimum(x, left)
    good_y = (2 * y <= t + v) & (t + v < 2 * d)
    good_area = 3 * overlap_x * overlap_y >= (r - x) * (d - y) + (u - left) * (v - t)
    return good_x & good_y & good_area


def cells_visible(cells, crops):
    return all(
        any(2 * x <= a + r < 2 * u and 2 * y <= b + t < 2 * v for x, y, u, v in crops)
        for a, b, r, t in cells
    )


def ceiling(page, targets):
    regions, valid = ink.spans(*page)
    output = []
    for entry in targets:
        grades = {}
        for kind in SLOTS:
            box = entry[kind + "_box"]
            key = ink.best_span((regions, valid), box)
            exact = matches(regions.reshape(-1, 4).T, box) & valid.ravel()
            grades[kind] = int(exact.any())
            grades["nearest_" + kind] = int(key >= 0 and exact[key])
        grades["joint"] = grades["heading"] * grades["date"]
        grades["nearest_joint"] = grades["nearest_heading"] * grades["nearest_date"]
        output.append(grades)
    return output


def places(value, target, boxes):
    hits = []
    centres = []
    for crop, kind in zip(value["parts"], SLOTS, strict=True):
        if crop is None:
            hits.append(0)
            centres.append(0)
            continue
        hits.append(int(matches(crop["box"], target[kind + "_box"])))
        if "start" in crop:
            pos = crop["start"]
            cuts = boxes[pos : pos + crop["width"]]
        else:
            cuts = [crop["box"]]
        centres.append(int(cells_visible(target[kind + "_cells"], cuts)))
    return dict(
        heading=hits[0],
        date=hits[1],
        joint=hits[0] * hits[1],
        heading_cells=centres[0],
        date_cells=centres[1],
        both_cells=centres[0] * centres[1],
        both_returned=int(all(c is not None for c in value["parts"])),
    )


def compare(item, own, other, foil, partner, boxes):
    report = places(own, item, boxes)
    swapped = places(other, partner, boxes)
    wrong = places(other, item, boxes)
    negative = [int(v is None) for v in foil["parts"]]
    return dict(
        report,
        negative=negative[0] * negative[1],
        negative_heading=negative[0],
        negative_date=negative[1],
        switched=int(own["parts"] != other["parts"]),
        exchange=swapped["joint"],
        exchange_wrong=wrong["joint"],
        exchange_pair=report["joint"] * swapped["joint"],
    )


def page_measures(record, physical, returned, locate):
    entries = record["entries"]
    targets = {r["id"]: r for r in entries}
    n = len(entries)
    check(all(d["next"] in targets for d in entries) and n >= 2, "cyclic partners")
    rects, lines = physical
    cuts = rects.tolist()
    possible = ceiling(physical, entries)
    leaf = record["pdf_page"]
    for face in production.FACES:
        selected = [r for r in returned if r["face"] == face]
        check(len(selected) == 2 * n, "two views")
        yes = {r["id"]: r["arms"] for r in selected if r["positive"]}
        no = {r["id"]: r["arms"] for r in selected if not r["positive"]}
        check(set(yes) == set(no) == set(targets), "every positive and foil")
        for item, cap in zip(entries, possible, strict=True):
            i = item["id"]
            donor = item["next"]
            scores = {}
            for mode in ARMS:
                v = compare(item, yes[i][mode], yes[donor][mode], no[i][mode], targets[donor], cuts)
                if mode != "ocr":
                    check(all(v[k] <= cap[k] for k in SLOTS), "exceeds possible overlap")
                scores[mode] = v
            for tag, admit in (
                ("success", scores["predict"]["joint"]),
                ("miss", not scores["predict"]["joint"]),
                ("predict_gain", scores["predict"]["joint"] > scores["fixed"]["joint"]),
                ("predict_loss", scores["predict"]["joint"] < scores["fixed"]["joint"]),
                ("false_acceptance", not scores["predict"]["negative"]),
            ):
                if admit:
                    locate.setdefault(
                        tag,
                        dict(
                            page=leaf,
                            id=i,
                            request=next(
                                u["visual"] for u in selected if u["positive"] and u["id"] == i
                            ),
                            response=commit(
                                no[i]["predict"] if tag == "false_acceptance" else yes[i]["predict"]
                            ),
                        ),
                    )
            yield dict(
                split=record["part"],
                page=leaf,
                id=i,
                other=donor,
                face=face,
                codes_differ=item["date"] != targets[donor]["date"],
                grades=scores,
                possible=cap,
            )


def aggregate(rows):
    n = len(rows)
    check(n > 0, "empty page")
    summary = {}
    for method in ARMS:
        summary[method] = {k: sum(r["grades"][method][k] for r in rows) for k in METRICS}
        check(summary[method]["joint"] == summary[method]["exchange"], "permutation check")
    caps = Counter()
    for r in rows:
        caps.update(r["possible"])
    return dict(
        n=n,
        split=rows[0]["split"],
        face=rows[0]["face"],
        page=rows[0]["page"],
        grades=summary,
        paired=sum(t["codes_differ"] for t in rows),
        possible=caps,
    )


def interval(v, indices):
    draws = v[indices].mean(1)
    a, b = np.percentile(draws, [2.5, 97.5])
    return dict(mean=float(v.mean()), lo=float(a), hi=float(b))


def compare_panel(data):
    n = len(data)
    size = np.asarray([a["n"] for a in data], dtype=np.float64)
    rng = np.random.default_rng(SEED)
    grid = rng.integers(n, size=(DRAWS, n))
    rates = {}
    report = {}

    def pooled(counts, names):
        score = np.asarray([[v[k] for k in names] for v in counts])
        per_page = score / size[:, None]
        result = {}
        for k, name in enumerate(names):
            result[name] = dict(
                hits=int(score[:, k].sum()),
                micro=float(score[:, k].sum() / size.sum()),
                mean=float(per_page[:, k].mean()),
            )
        return dict(zip(names, per_page.T, strict=True)), result

    for m in ARMS:
        rates[m], report[m] = pooled([row["grades"][m] for row in data], METRICS)
    _, possible = pooled([row["possible"] for row in data], list(data[0]["possible"]))
    contrasts = {
        a + "/" + b: {
            k: interval(rates[a][k] - rates[b][k], grid)
            for k in ("heading", "date", "joint", "negative")
        }
        for a, b in CONTRASTS
    }
    return dict(
        n=int(size.sum()),
        pages=n,
        different=sum(row["paired"] for row in data),
        possible=possible,
        methods=report,
        paired=contrasts,
    )


def decision(panels):
    automatic = {}
    predictive = {}
    frame = {}
    for key, case in panels.items():
        direct = case["methods"]["predict"]
        paired = case["paired"]
        automatic[key] = dict(
            majority=all(direct["joint"][k] > 0.5 for k in ("mean", "micro")),
            absence=all(direct["negative"][k] >= 0.9 for k in ("mean", "micro")),
            challenged=all(
                paired["predict/" + m]["joint"]["lo"] > 0.0 for m in ("predict-blind", "raw")
            ),
        )
        if key.endswith("ordinary"):
            predictive[key] = paired["predict/fixed"]["joint"]["lo"] > 0.0
        fixed, learned = [case["methods"][m] for m in ("fixed", "learned")]
        frame[key] = all(
            fixed[z][k] >= learned[z][k] - 0.02 for z in ("joint", "negative") for k in ("mean", "micro")
        )
    sizes = read(plan.REG)["counts"]
    return dict(
        automatic=all(all(d.values()) for d in automatic.values()),
        predictive=all(predictive.values()),
        fixed=all(frame.values()) and sizes["fixed"]["reader"] <= sizes["learned"]["reader"],
        detail=dict(predict=automatic, prediction=predictive, frame=frame),
    )


def grade(pin, audit):
    start = production.begin()
    check(not any(p.exists() for p in (RESULT, PRIVATE, TABLE)), "preserve prior answers")
    sealed, paths = validated(pin, audit)
    inputs = plan.inputs(read(plan.REG)["ledger"])["pages"]
    all_rows = []
    counts = []
    outputs = {}
    samples = {}
    with fitz.open(AYTO) as doc:
        for split in production.COHORT:
            meta = [t for t in inputs if t["part"] == split]
            gold = references(split, meta, doc)
            spot = {}
            for r, m in zip(gold, meta, strict=True):
                with np.load(plan.data_path(m)) as f:
                    visual = f["phase_boxes"], f["phase_lines"]
                p = list(unpack(paths[m["page"]]))
                rows = list(page_measures(r, visual, p, spot))
                all_rows.extend(rows)
                for face in production.FACES:
                    counts.append(aggregate([t for t in rows if t["face"] == face]))
            samples[split] = spot
            for face in production.FACES:
                outputs[split + "/" + face] = compare_panel(
                    [x for x in counts if x["split"] == split and x["face"] == face]
                )
    check(sha(production.FREEZE) == pin, "release changed")
    pack(PRIVATE, all_rows)
    pack(TABLE, counts)
    write(
        RESULT,
        dict(
            native=pin,
            audit=audit,
            assessment=sha(__file__),
            seed=SEED,
            draws=DRAWS,
            panels=outputs,
            decisions=decision(outputs),
            first=samples,
            pages=sha(TABLE),
            measurements=sha(PRIVATE),
            cost=production.cost(start),
        ),
    )
    print(sha(RESULT), decision(outputs), flush=True)


if __name__ == "__main__":
    grade(*sys.argv[1:])
