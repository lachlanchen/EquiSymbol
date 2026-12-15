"""Measure book localization per entry with a separate entire-page bootstrap."""

from collections import Counter
from pathlib import Path
import sys
import fitz
import numpy as np
from research import grade_book_point as original
from research import emit_ilm_palette as run
from research.emit_ilm_palette import (
    book,
    enrolled,
    sha,
    check,
    unpack,
    pack,
    write,
    read,
    HOME,
    FACES,
    PARENTS,
    MODES,
)
from research.audit_ilm_palette import validated

METRICS = original.METRICS
RESULT = HOME / "result.json"
BY_PAGE = HOME / "pages.jsonl.gz"
ITEMS = run.CACHE / "measurements.jsonl.gz"
SEED = 20261230
DRAWS = 10000
CHANGES = (
    "heading",
    "date",
    "either",
    "both",
    "absent_heading",
    "absent_date",
    "absent_either",
    "absent_both",
)


def change(old, now):
    values = []
    for condition in (True, False):
        h, d = [
            int(i != j) for i, j in zip(old[condition]["index"], now[condition]["index"], strict=True)
        ]
        values.extend([h, d, max(h, d), min(h, d)])
    return dict(zip(CHANGES, values, strict=True))


def score(page, targets, stream):
    leaf = page["page"]
    check(leaf == targets["pdf_page"] == stream["page"], "aligned page")
    with np.load(book.plan.data_path(page), allow_pickle=False) as f:
        rect = f["phase_boxes"].tolist()
    entries = targets["entries"]
    gold = {q["id"]: q for q in entries}
    n = len(entries)
    out = {}
    for b in stream["batches"]:
        tag = b["face"], b["parent"], b["mode"]
        arr = out.setdefault(tag, [])
        check(b["start"] == len(arr), "batch order")
        arr.extend(b["replies"])
    for face in FACES:
        for parent in PARENTS:
            m = {mode: out[face, parent, mode] for mode in MODES}
            check(all(len(v) == 2 * n for v in m.values()), "number of positives and negatives")
            members = {v["id"]: j for j, v in enumerate(entries)}
            for i, t in enumerate(entries):
                j = members[t["next"]]
                pair = {}
                positions = {}
                for mode, y in m.items():
                    pair[mode] = original.compare(t, y[i], y[j], y[n + i], gold[t["next"]], rect)
                    positions[mode] = {True: y[i], False: y[n + i]}
                delta = {k: change(positions["raw"], positions[k]) for k in MODES[1:]}
                yield dict(
                    split=page["part"],
                    page=leaf,
                    id=t["id"],
                    face=face,
                    reader=parent,
                    marks=pair,
                    changes=delta,
                )


def crossings(a, b):
    return dict(gains=int(a > b), losses=int(a < b))


def total(rows):
    def counts(field, methods):
        d = {}
        for item in methods:
            v = Counter()
            for r in rows:
                v.update(r[field][item])
            d[item] = v
        return d

    score = counts("marks", MODES)
    change_counts = counts("changes", MODES[1:])
    changes = {}
    for control in MODES[:2]:
        v = Counter()
        for row in rows:
            s = row["marks"]
            v.update(crossings(s["align"]["joint"], s[control]["joint"]))
        check(
            v["gains"] - v["losses"] == score["align"]["joint"] - score[control]["joint"],
            "paired transitions",
        )
        changes[control] = v
    check(all(g["joint"] == g["exchange"] for g in score.values()), "same cyclic score")
    return dict(
        **{k: rows[0][k] for k in ("page", "split", "face", "reader")},
        n=len(rows),
        counts=score,
        changes=change_counts,
        transitions=changes,
    )


def panels(parts, grid):
    groups = [r["n"] for r in parts]
    n = sum(groups)
    size = np.array(groups, dtype=np.float64)
    results = {}
    rates = {}
    for mode in MODES:
        rates[mode] = {}
        measures = {}
        for stat in METRICS:
            observations = np.array([r["counts"][mode][stat] for r in parts])
            rates[mode][stat] = v = observations / size
            measures[stat] = dict(
                hits=int(observations.sum()),
                micro=float(observations.sum() / n),
                **original.interval(v, grid),
            )
        results[mode] = measures
    delta = {
        ctrl: {
            k: original.interval(rates["align"][k] - rates[ctrl][k], grid)
            for k in ("joint", "heading", "date", "negative", "both_cells")
        }
        for ctrl in MODES[:2]
    }
    check(all(np.array_equal(rates[k]["joint"], rates[k]["exchange"]) for k in MODES), "permutation")
    extra = {}
    for field in ("changes", "transitions"):
        extra[field] = {
            k: {stat: sum(p[field][k][stat] for p in parts) for stat in parts[0][field][k]}
            for k in parts[0][field]
        }
    return dict(entries=n, pages=len(groups), score=results, gains=delta, **extra), rates


def assess(rows):
    counts = []
    law = {}
    verdict = {}
    for split in book.COHORT:
        law[split] = {}
        verdict[split] = {}
        members = [p for p in rows if p["split"] == split]
        pages = list(dict.fromkeys(r["page"] for r in members))
        grid = np.random.Generator(np.random.PCG64(SEED)).integers(
            0, len(pages), size=(DRAWS, len(pages))
        )
        for parent in PARENTS:
            group = law[split][parent] = {}
            rates = {}
            for face in FACES:
                selected = [r for r in members if r["face"] == face and r["reader"] == parent]
                cases = [total([r for r in selected if r["page"] == k]) for k in pages]
                group[face], rates[face] = panels(cases, grid)
                counts.extend(cases)
            gap = {}
            for k in MODES[:2]:
                diffs = [rates[face]["align"]["joint"] - rates[face][k]["joint"] for face in FACES[1:]]
                gap[k] = original.interval(np.mean(diffs, axis=0), grid)
            group["altered"] = gap
            verdict[split][parent] = decision(group)
    return counts, law, verdict


def decision(group):
    facts = dict(
        ordinary=not any(any(group["ordinary"]["changes"][k].values()) for k in MODES[1:]),
        gains={k: v["lo"] > 0 for k, v in group["altered"].items()},
        coverage={},
        negatives={},
    )
    for face in FACES[1:]:
        score = group[face]["score"]["align"]
        facts["coverage"][face] = all(score["joint"][k] > 0.5 for k in ("micro", "mean"))
        facts["negatives"][face] = all(score["negative"][k] >= 0.90 for k in ("micro", "mean"))
    facts["qualified"] = facts["ordinary"] and all(
        all(facts[k].values()) for k in ("gains", "coverage", "negatives")
    )
    return facts


def graded(pin):
    check(sha(RESULT) == pin, "external result seal")
    g = read(RESULT)
    check(
        g["program"] == sha(Path(__file__)) and g["items"] == sha(ITEMS) and g["pages"] == sha(BY_PAGE),
        "measurement bindings",
    )
    validated(g["native"], g["audit"])
    return g


def main(pin, proof):
    t = book.begin()
    check(not any(p.exists() for p in (RESULT, BY_PAGE, ITEMS)), "retain grade release")
    validated(pin, proof)
    stored = list(unpack(run.EMISSIONS))
    rows = []
    with fitz.open(book.AYTO) as doc:
        for split in book.COHORT:
            sources = enrolled.inputs(split)
            references = original.references(split, sources, doc)
            records = [r for r in stored if r["split"] == split]
            for args in zip(sources, references, records, strict=True):
                rows.extend(score(*args))
    check(len(rows) == 573 * 8, "all positive-negative pairs")
    counts, law, verdict = assess(rows)
    pack(BY_PAGE, counts)
    pack(ITEMS, rows)
    eligible = all(g["fixed"]["qualified"] for g in verdict.values())
    write(
        RESULT,
        dict(
            program=sha(Path(__file__)),
            native=pin,
            audit=proof,
            items=sha(ITEMS),
            pages=sha(BY_PAGE),
            panels=law,
            seed=SEED,
            draws=DRAWS,
            conditions=verdict,
            decision="align" if eligible else "raw",
            cost=book.cost(t),
        ),
    )
    print(sha(RESULT), verdict)


if __name__ == "__main__":
    main(*sys.argv[1:])
