"""Sharp retrospective limits for a fixed page and key-length policy."""

from __future__ import annotations
from collections import defaultdict, Counter
import sys

import numpy as np

from radial.ilm import ink
from research.ilm_book_addresses import HOME, CACHE, sha, check, read, write, unpack, PREPARE
from research import ilm_book_training as plan
from research.emit_book_point import begin, cost, COHORT, FACES
from research.grade_book_point import RESULT, PRIVATE, matches
from research.check_book_point import validated
from research.recount_book_point import TARGET

PLAN = HOME / "length.md"
OUT = HOME / "ceiling.json"


def sets(reachable):
    """An integer encodes all requests accepting a given single interval."""
    seen = defaultdict(int)
    for j, choices in enumerate(reachable):
        for pos in choices:
            seen[pos] |= 1 << j
    return set(seen.values()) | {0}


def capacity(first, second):
    if len(first) != len(second):
        raise ValueError("Unmatched fields")
    a, b = sets(first), sets(second)
    return max((x & y).bit_count() for x in a for y in b)


def limit(items, budget):
    if budget < 0 or any(n < 0 or r < 0 for n, r in items):
        raise ValueError("Nonnegative budget and gains required")
    value = [0] * (budget + 1)
    for n, r in items:
        for k in range(budget, n - 1, -1):
            value[k] = max(value[k], r + value[k - n])
    return value[-1]


def changes(a, b):
    return tuple(a["index"]) != tuple(b["index"])


def empirical(g, mode, queries, actual):
    taken = {tuple(v["arms"][mode]["index"]) for v in queries}
    pos, neg = 0, 0
    for v in queries:
        metric = actual[v["id"]]["grades"][mode]
        pos += int(v["positive"]) * metric["joint"]
        neg += int(not v["positive"]) * metric["negative"]
    g["positive"] += pos
    g["refusal"] += neg
    if len(taken) != 1:
        g["unstable_classes"] += 1
        g["unstable_questions"] += len(queries)


def main(estimate, certificate, design):
    start = begin()
    check(
        not OUT.exists()
        and sha(PLAN) == design
        and sha(RESULT) == estimate
        and sha(TARGET) == certificate,
        "closure",
    )
    grade = read(RESULT)
    check(
        read(TARGET)["grade"] == estimate and sha(PRIVATE) == grade["measurements"],
        "check terminal joins",
    )
    _, paths = validated(grade["native"], grade["audit"])
    results = list(unpack(PRIVATE))
    meta = {p["page"]: p for p in read(plan.LEDGER)["pages"]}
    reports = {}
    for split in COHORT:
        path = CACHE / (split + ".references.jsonl.gz")
        check(sha(path) == read(PREPARE)["private"][path.name], "book references")
        cases = list(unpack(path))
        blind = {
            f: {m + "-blind": Counter(unstable_classes=0, unstable_questions=0) for m in plan.FITS}
            for f in FACES
        }
        terms = []
        same = {
            f: {m: Counter() for m in (*plan.FITS, *(m + "-blind" for m in plan.FITS), "raw")}
            for f in FACES
        }
        stats = Counter()
        for page in cases:
            leaf = page["pdf_page"]
            targets = {p["id"]: p for p in page["entries"]}
            with np.load(plan.data_path(meta[leaf])) as f:
                rectangles, valid = ink.spans(f["phase_boxes"], f["phase_lines"])
                length = f["length"].tolist()
            allowed = {
                key: [
                    np.flatnonzero(
                        valid.ravel() & matches(rectangles.reshape(-1, 4).T, v[k + "_box"])
                    ).tolist()
                    for k in ("heading", "date")
                ]
                for key, v in targets.items()
            }
            replies = list(unpack(paths[leaf]))
            classes = defaultdict(set)
            for i, size in enumerate(length):
                classes[size].add(i)
            for size, members in classes.items():
                group = [allowed[replies[i]["id"]] for i in members if replies[i]["positive"]]
                good = capacity([r[0] for r in group], [r[1] for r in group])
                absent = len(members) - len(group)
                terms.append((absent, good))
                stats["positives"] += len(group)
                stats["negatives"] += absent
                stats["both_kinds"] += int(bool(absent and group))
                stats["positive_in_mixed"] += len(group) * int(absent > 0)
                for face in FACES:
                    laid = [v for v in replies if v["face"] == face]
                    actual = {v["id"]: v for v in results if v["page"] == leaf and v["face"] == face}
                    questions = [laid[i] for i in sorted(members)]
                    for m in blind[face]:
                        empirical(blind[face][m], m, questions, actual)
                    by = {v["id"]: v for v in questions if v["positive"]}
                    for key, record in by.items():
                        donor = targets[key]["next"]
                        if donor not in by:
                            continue
                        for mode, tot in same[face].items():
                            t = actual[key]["grades"][mode]
                            altered = changes(record["arms"][mode], by[donor]["arms"][mode])
                            check(altered == bool(t["switched"]), "different exchange count")
                            tot.update(
                                dict(
                                    pairs=1,
                                    changes=int(altered),
                                    joint=t["joint"],
                                    both=t["exchange_pair"],
                                    wrong=t["exchange_wrong"],
                                )
                            )
        size = stats["negatives"]
        check(size == stats["positives"], "request balance")
        reports[split] = dict(
            counts=stats,
            classes=len(terms),
            upper_positive=sum(r for n, r in terms),
            upper_overall=sum(max(n, r) for n, r in terms),
            budget=size // 10,
            upper_at_budget=limit(terms, size // 10),
            suppressed=blind,
            same_length=same,
        )
    write(
        OUT,
        dict(
            grade=estimate,
            recount=certificate,
            plan=design,
            implementation=sha(__file__),
            results=reports,
            cost=cost(start),
        ),
    )
    print(sha(OUT), cost(start))


if __name__ == "__main__":
    main(*sys.argv[1:])
