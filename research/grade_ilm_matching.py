"""Score original book questions under independent, page and split-level alignment."""

from collections import Counter
from pathlib import Path
import sys
import fitz
import numpy as np

from research import read_ilm_matching as run
from research import grade_ilm_palette as prev
from research import grade_book_point as rules
from research.emit_ilm_palette import PARENTS
from research.read_ilm_matching import (
    HOME,
    ROUTES,
    FACES,
    book,
    check,
    unpack,
    pack,
    sha,
    write,
)

OUT = HOME / "result.json"
PAGES = HOME / "pages.jsonl.gz"
ITEMS = run.CACHE / "items.jsonl.gz"


def measure(source, gold, emitted, control):
    leaf = emitted["page"]
    check(leaf == gold["pdf_page"] == source["page"], "page")
    with np.load(book.plan.data_path(source)) as a:
        boxes = a["phase_boxes"].tolist()
    positive = gold["entries"]
    n = len(positive)
    index = {r["id"]: i for i, r in enumerate(positive)}
    grouped = {}
    for batch in emitted["batches"]:
        key = (batch["parent"], batch["face"], batch["mode"])
        records = grouped.setdefault(key, [])
        check(len(records) == batch["start"], "batch")
        records.extend(batch["replies"])
    check(len(grouped) == len(FACES) * len(PARENTS) * len(ROUTES), "number of arms")
    check(len(control) == n * len(PARENTS) * len(FACES), "original page")
    for model in PARENTS:
        for face in FACES:
            groups = {t: grouped[model, face, t] for t in ROUTES}
            check(all(len(v) == 2 * n for v in groups.values()), "case count")
            for i, row in enumerate(positive):
                a = index[row["next"]]
                check(i != a, "partner")
                scores = {}
                changes = {}
                seen = {}
                for mode, answers in groups.items():
                    scores[mode] = rules.compare(
                        row, answers[i], answers[a], answers[n + i], positive[a], boxes
                    )
                    seen[mode] = {True: answers[i], False: answers[n + i]}
                    if mode != "align":
                        changes[mode] = prev.change(seen["align"], seen[mode])
                        changes[mode].update(
                            prev.crossings(scores[mode]["joint"], scores["align"]["joint"])
                        )
                check(scores["align"] == control[model, face, row["id"]], "replicate old measurement")
                yield dict(
                    split=source["part"],
                    page=leaf,
                    reader=model,
                    face=face,
                    id=row["id"],
                    score=scores,
                    changes=changes,
                )


def total(records, physical):
    y = records[0]
    out = {key: y[key] for key in ("split", "reader", "face", "page")}
    out["n"] = len(records)
    out["marks"] = physical
    for field in ("score", "changes"):
        out[field] = {}
        for k in y[field]:
            c = Counter()
            for r in records:
                c.update(r[field][k])
            out[field][k] = c
            if field == "score":
                check(c["joint"] == c["exchange"], "paired cyclic run")
    return out


def aggregate(pages):
    results = {}
    for split in book.COHORT:
        report = results[split] = {}
        scope = [p for p in pages if p["split"] == split]
        ids = list(dict.fromkeys(p["page"] for p in scope))
        grid = np.random.Generator(np.random.PCG64(prev.SEED)).integers(
            0, len(ids), size=(prev.DRAWS, len(ids))
        )
        for reader in PARENTS:
            result = report[reader] = {}
            altered = {}
            for face in FACES:
                selected = [p for p in scope if p["reader"] == reader and p["face"] == face]
                check([p["page"] for p in selected] == ids, "order")
                n = np.array([p["n"] for p in selected])
                mark_counts = [p["marks"]["info"]["distinct"] for p in selected]
                summary = result[face] = dict(
                    questions=int(n.sum()),
                    pages=len(n),
                    distinct=dict(
                        lo=min(mark_counts),
                        hi=max(mark_counts),
                        mean=float(np.mean(mark_counts)),
                        all=sum(i == 26 for i in mark_counts),
                    ),
                    scores={},
                    changes={},
                    projection={},
                    differences={},
                )
                rates = {}
                for mode in ROUTES:
                    summary["scores"][mode] = {}
                    rates[mode] = {}
                    for stat in rules.METRICS:
                        data = np.asarray([p["score"][mode][stat] for p in selected])
                        rates[mode][stat] = data / n
                        summary["scores"][mode][stat] = int(data.sum())
                    projection = Counter()
                    for p in selected:
                        projection.update(p["marks"][mode])
                    summary["projection"][mode] = projection
                    if mode != "align":
                        changes = Counter()
                        for p in selected:
                            changes.update(p["changes"][mode])
                        summary["changes"][mode] = changes
                        d = {
                            name: rates[mode][name] - rates["align"][name]
                            for name in ("joint", "negative", "both_cells", "heading", "date")
                        }
                        summary["differences"][mode] = {
                            name: rules.interval(v, grid) for name, v in d.items()
                        }
                        if face != "ordinary":
                            altered.setdefault(mode, []).append(d["joint"])
            result["gap"] = {m: rules.interval(np.mean(v, axis=0), grid) for m, v in altered.items()}
            result["passed"] = bool(
                result["gap"]["page"]["lo"] > 0
                and result["ordinary"]["projection"]["page"]["changed"] == 0
                and all(
                    result[f]["scores"]["page"]["negative"] >= result[f]["scores"]["align"]["negative"]
                    for f in FACES
                )
            )
    return results


def main(pin, reference):
    start = book.begin()
    check(not any(p.exists() for p in [OUT, PAGES, ITEMS]), "prior completion")
    freeze = run.sealed(pin)
    previous = prev.graded(reference)
    check(previous["native"] == freeze["bindings"]["native"], "original cohort")
    control = {}
    for y in unpack(prev.ITEMS):
        control.setdefault((y["split"], y["page"]), {})[y["reader"], y["face"], y["id"]] = y["marks"][
            "align"
        ]
    saved = list(unpack(run.DEST))
    items = []
    pages = []
    with fitz.open(book.AYTO) as doc:
        for split in book.COHORT:
            inputs = run.enrolled.inputs(split)
            gold = rules.references(split, inputs, doc)
            records = [r for r in saved if r["split"] == split]
            for x, t, r in zip(inputs, gold, records, strict=True):
                result = list(measure(x, t, r, control[split, r["page"]]))
                items.extend(result)
                for parent in PARENTS:
                    for face in FACES:
                        pages.append(
                            total(
                                [v for v in result if v["reader"] == parent and v["face"] == face],
                                r["marks"][face],
                            )
                        )
    check(len(pages) == 65 * 8 and len(items) == 573 * 8, "all pages and pairs")
    results = aggregate(pages)
    pack(PAGES, pages)
    pack(ITEMS, items)
    write(
        OUT,
        dict(
            program=sha(Path(__file__)),
            native=pin,
            previous=reference,
            pages=sha(PAGES),
            items=sha(ITEMS),
            record=results,
            decision=all(r["fixed"]["passed"] for r in results.values()),
            cost=book.cost(start),
        ),
    )
    print(sha(OUT), [x["fixed"]["passed"] for x in results.values()])


if __name__ == "__main__":
    main(*sys.argv[1:])
