"""A prospective direct-value test on the original WikiSQL training and development splits."""

import sys
from collections import Counter
from unicodedata import normalize
import json
from . import study as s
from .study import c
from .archives import DIR, TRANSFER, READ


def letters(value):
    return "".join(a for a in normalize("NFKC", str(value)).casefold() if a.isalnum())


def order(i):
    return c.digest(f"visual-wikisql-20270103/{i}")


def raw(lines):
    assert lines in READ
    with open(DIR / lines, "rb") as stream:
        for line in stream:
            yield json.loads(line)


def text(rows):
    return "\n".join("\t".join(line) for line in rows)


def table(row):
    grid = [[str(cell) for cell in r] for r in (row["header"], *row["rows"])]
    canonical = [[letters(cell) for cell in r] for r in grid]
    tag = c.digest(json.dumps(canonical, ensure_ascii=False, separators=(",", ":")))
    return grid, canonical, tag


def shapes(grid, canonical):
    h = len(grid) - 1
    w = len(grid[0])
    if not 2 <= h <= 14 or not 2 <= w <= 10 or w * (h + 1) > 120:
        return "dimensions"
    if any(len(r) != w for r in grid):
        return "ragged"
    if any(not ch for ch in canonical[0]) or len(set(canonical[0])) != w:
        return "invalid_header"
    if len(set(map(tuple, canonical[1:]))) < 2:
        return "indistinct_rows"
    if len(text(grid)) > 800:
        return "long"
    if any(any(ch in v for ch in "\r\n\t") for row in grid for v in row):
        return "embedded_separator"


def select(row, grid, normal):
    q = row["question"]
    query = row["sql"]
    if query["agg"] or len(query["conds"]) != 1:
        return "operation"
    key, op, value = query["conds"][0]
    column = query["sel"]
    if op or key == column:
        return "condition"
    if not (0 <= key < len(normal[0]) and 0 <= column < len(normal[0])):
        return "column"
    value = letters(value)
    if len(value) < 2 or value not in letters(q):
        return "unmentioned"
    hits = [
        (i, j)
        for i, r in enumerate(normal[1:], 1)
        for j, g in enumerate(r)
        if g == value
    ]
    if len(hits) != 1 or hits[0][1] != key:
        return "ambiguous_key"
    i = hits[0][0]
    if not grid[i][column].strip() or normal[i][column] == value:
        return "answer"
    return dict(prompt=q, at=[i, key, column])


def partition(part, prev=None):
    counts = Counter()
    cases = []
    tables = {}
    identifiers = set()
    signatures = set()
    questions = set()
    for ix, item in enumerate(raw(part + ".tables.jsonl")):
        label = item["id"]
        assert label not in identifiers
        identifiers.add(label)
        grid, normal, tag = table(item)
        signatures.add(tag)
        reason = shapes(grid, normal)
        if prev and (label in prev[0] or tag in prev[1]):
            reason = "train_table"
        tables[label] = (
            ix,
            tag,
            reason,
            grid if not reason else None,
            normal if not reason else None,
        )
    for i, item in enumerate(raw(part + ".jsonl")):
        counts["all"] += 1
        q = letters(item["question"])
        questions.add(q)
        t = item["table_id"]
        line, tag, error, grid, normal = tables[t]
        if prev and q in prev[2]:
            error = "train_question"
        if error:
            counts[error] += 1
            continue
        result = select(item, grid, normal)
        if isinstance(result, str):
            counts[result] += 1
            continue
        cases.append(
            dict(
                grid=grid,
                id=t,
                line=line,
                example=i,
                rank=order(i),
                sha=c.digest(text(grid)),
                canonical=tag,
                **result,
            )
        )
        counts["kept"] += 1
    assert sum(counts.values()) == 2 * counts["all"]
    info = dict(
        counts=counts, tables=len(tables), eligible_tables=len({v["id"] for v in cases})
    )
    return cases, info, (identifiers, signatures, questions)


def main(pin):
    t, b, prev = s.begin(
        "selection",
        [
            s.R / "selection.py",
            s.R / "archives.py",
            c.check(s.A / "transfer.md", TRANSFER),
        ],
        "archives",
        pin,
    )
    train, traininfo, seen = partition("train")
    print(traininfo, flush=True)
    dev, devinfo, _ = partition("dev", seen)
    print(devinfo, flush=True)
    selected = []
    kept = set()
    for row in sorted(dev, key=lambda r: r["rank"]):
        if row["id"] in kept:
            continue
        kept.add(row["id"])
        selected.append(row)
        if len(selected) == 64:
            break
    assert selected and all(
        q["id"] not in seen[0]
        and q["canonical"] not in seen[1]
        and letters(q["prompt"]) not in seen[2]
        for q in selected
    )
    files = {
        name: c.rows(s.W / name, items)
        for name, items in (
            ("wiki-training.jsonl.gz", train),
            ("wiki-dev.jsonl.gz", selected),
        )
    }
    cohort = [
        dict(
            table=row["id"],
            table_line=row["line"],
            example=row["example"],
            rank=row["rank"],
            source=row["sha"],
            question=c.digest(row["prompt"]),
        )
        for row in selected
    ]
    print("selected", len(selected), flush=True)
    s.finish(
        "selection",
        t,
        b,
        files,
        archives=pin,
        train=traininfo,
        dev=devinfo,
        tables=len(kept),
        normalized=len({r["canonical"] for r in selected}),
        cases=cohort,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
