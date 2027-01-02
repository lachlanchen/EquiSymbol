"""Intersect printed evidence with executable, unambiguous WikiSQL references."""

from collections import Counter
from contextlib import closing
from fractions import Fraction
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tarfile
from tempfile import TemporaryDirectory
from unicodedata import category

from equisymbol.reading_sets.amount import read, present
from research.reading_tables import study as old, selection as a
from research.reading_tables.archives import DIR

from . import study as s
from .study import c

SOURCE = "a294c9afe51944fa4f76171640a056639e1f9ba1b0718939e7b51a8f7de2327f"
PRIOR = "9e718f72ee070548521649fae99ae697fa1a4ac31a32cbc3c3dff320910a9fe4"
FUN = ("", "MAX", "MIN", "COUNT", "SUM", "AVG")
SIGN = ("=", ">", "<")


def order(i):
    return c.digest(f"row-set-v1/{i}")


def plain(s):
    return not any(category(m) in ("Cc", "Cs", "Co", "Cf", "Zl", "Zp") for m in s)


def scalar(x, typ):
    if typ == "text":
        return str(x).lower()
    assert typ == "real"
    v = read(x)
    if v is None or abs(v) > 2**52 or Fraction(str(float(v))) != v:
        return None
    return v


def dbvalue(x):
    return float(x) if isinstance(x, Fraction) else x


def compatible(value, observed):
    if value is None:
        return False
    if isinstance(value, str):
        return observed == value
    return isinstance(observed, (int, float)) and abs(float(value) - observed) < 1e-6


def usable(header, data, types, name, db):
    table = "table_" + name.replace("-", "_")
    assert re.fullmatch("table_[0-9_]+", table)
    fields = ",".join(f"col{k}" for k in range(len(header)))
    try:
        st = db.execute(f"SELECT rowid,{fields} FROM {table} ORDER BY rowid")
    except sqlite3.OperationalError:
        return "table_missing"
    assert len(types) == len(header)
    matrix = [[scalar(v, typ) for v, typ in zip(row, types)] for row in data]
    rows = st.fetchall()
    if len(rows) != len(matrix) or any(y[0] != i for i, y in enumerate(rows, 1)):
        return "row_id"
    # The original type annotation occasionally marks a mixed column as real.
    # A nonnumber can remain visible as database text, but never participates
    # in a numeric predicate or a non-count aggregation.
    for row, origin, out in zip(matrix, data, rows):
        for j, (v, x, y) in enumerate(zip(row, origin, out[1:])):
            if v is None:
                if x.lower() != y:
                    return "mixed_column"
            elif not compatible(v, y):
                return "row_mismatch"
    return (table, matrix)


def execute(question, grid, types, source, db):
    q = question["question"]
    if not a.letters(q) or len(q) > 240 or not plain(q):
        return "question"
    sel = question["sql"]
    op = sel["agg"]
    k = sel["sel"]
    conditions = sel["conds"]
    if op not in range(6) or k not in range(len(types)):
        return "operation"
    if not op and not conditions:
        return "unconditional_lookup"
    if len(conditions) > 4 or len(set(v[0] for v in conditions)) != len(conditions):
        return "conditions"
    table, matrix = source
    args = []
    kept = list(range(1, len(grid)))
    filters = []
    for j, rel, v in conditions:
        if j not in range(len(types)) or rel not in range(3):
            return "condition_type"
        ref = scalar(v, types[j])
        if ref is None or any(r[j] is None for r in matrix):
            return "ambiguous_condition"
        filters.append(f"col{j} {SIGN[rel]} ?")
        args.append(dbvalue(ref))
        kept = [
            i
            for i in kept
            if (lambda x: (x == ref, x > ref, x < ref)[rel])(matrix[i - 1][j])
        ]
    if not kept:
        return "empty"
    if not op and len(kept) != 1:
        return "multiple"
    if op not in (0, 3) and (types[k] != "real" or any(r[k] is None for r in matrix)):
        return "nonnumeric"
    if op == 3:
        value = Fraction(len(kept))
    elif op == 0:
        value = grid[kept[0]][k]
        if not value.strip():
            return "blank"
    else:
        items = [matrix[i - 1][k] for i in kept]
        value = {1: max, 2: min, 4: sum, 5: lambda x: sum(x) / len(x)}[op](items)
    query = f" FROM {table}" + (" WHERE " + " AND ".join(filters) if filters else "")
    rowids = [
        r[0] for r in db.execute("SELECT rowid" + query + " ORDER BY rowid", args)
    ]
    col = f"col{k}"
    request = f"{FUN[op]}({col})" if op else col
    actual = db.execute("SELECT " + request + query, args).fetchall()
    check = (
        value
        if op
        else (
            matrix[kept[0] - 1][k]
            if matrix[kept[0] - 1][k] is not None
            else value.lower()
        )
    )
    if rowids != kept or len(actual) != 1 or not compatible(check, actual[0][0]):
        return "database"
    if op == 3 and any(not any(x.strip() for x in grid[i]) for i in kept):
        return "empty_record"
    return dict(
        rows=kept,
        column=k,
        op=s.OPS[op],
        value=present(value) if op else value,
        conditions=len(args),
    )


def more(cases):
    return dict(
        n=len(cases),
        operations=Counter(z["label"]["op"] for z in cases),
        conditions=Counter(str(z["label"]["conditions"]) for z in cases),
        support=Counter(str(len(z["label"]["rows"])) for z in cases),
        ids=len(set(z["id"] for z in cases)),
    )


def partition(part, db, train=None, previous=None):
    pool = {}
    identifiers = set()
    signatures = set()
    questions = set()
    counts = Counter()
    cases = []
    for i, t in enumerate(a.raw(part + ".tables.jsonl")):
        name = t["id"]
        assert name not in identifiers
        grid, norm, tag = a.table(t)
        reason = a.shapes(grid, norm)
        if not reason and any(not plain(v) for row in grid for v in row):
            reason = "nonprinting"
        if train and (name in train[0] or tag in train[1]):
            reason = "trained"
        if previous and (name in previous[0] or tag in previous[1]):
            reason = "previous"
        identifiers.add(name)
        signatures.add(tag)
        if not reason:
            test = usable(grid[0], grid[1:], t["types"], name, db)
            if isinstance(test, str):
                reason = test
        pool[name] = reason or (grid, tag, i, t["types"], test)
    for i, v in enumerate(a.raw(part + ".jsonl")):
        name = v["table_id"]
        q = a.letters(v["question"])
        questions.add(q)
        spec = pool[name]
        if train and q in train[2]:
            spec = "trained_question"
        if previous and q in previous[2]:
            spec = "previous_question"
        if isinstance(spec, str):
            counts[spec] += 1
            continue
        grid, tag, line, types, source = spec
        outcome = execute(v, grid, types, source, db)
        if isinstance(outcome, str):
            counts[outcome] += 1
            continue
        if (
            train
            and outcome["op"] != "lookup"
            and not 2 <= len(outcome["rows"]) <= len(grid) - 2
        ):
            counts["not_subset"] += 1
            continue
        counts["kept"] += 1
        cases.append(
            dict(
                id=name,
                prompt=v["question"],
                grid=grid,
                sha=c.digest(a.text(grid)),
                canonical=tag,
                table_line=line,
                line=i,
                rank=order(i),
                label=outcome,
            )
        )
    return (
        cases,
        dict(
            questions=sum(counts.values()),
            tables=len(pool),
            counts=counts,
            eligible=more(cases),
        ),
        (identifiers, signatures, questions),
    )


def choose(allrows):
    used = set()
    pool = []
    for lookup, limit in ((False, 128), (True, 64)):
        batch = []
        seen = set(used)
        for x in sorted(allrows, key=lambda y: y["rank"]):
            if (x["label"]["op"] == "lookup") != lookup:
                continue
            tag = {
                ("id", x["id"]),
                ("sha", x["canonical"]),
                ("q", a.letters(x["prompt"])),
            }
            if not seen.isdisjoint(tag):
                continue
            seen.update(tag)
            batch.append((x, tag))
        if not lookup:
            picks = {
                x["line"]
                for sign in (True, False)
                for x in [
                    item
                    for item, _ in batch
                    if (item["label"]["op"] == "count") == sign
                ][:64]
            }
            batch.sort(key=lambda pair: pair[0]["line"] not in picks)
        for x, tag in batch[:limit]:
            assert used.isdisjoint(tag)
            used.update(tag)
            pool.append(x)
    return pool


def main(pin):
    assert pin == s.PLAN
    clock, b, _ = s.begin(
        "admit",
        [
            s.R / "admit.py",
            s.E / "amount.py",
            s.E / "__init__.py",
            old.path("archives"),
            old.path("selection"),
            old.R / "study.py",
            old.R / "archives.py",
            old.R / "selection.py",
        ],
    )
    old.read("archives", SOURCE)
    earlier = old.read("selection", PRIOR)
    prev = old.lines("wiki-dev.jsonl.gz", earlier)
    assert len(prev) == 64
    previous = (
        {x["id"] for x in prev},
        {x["canonical"] for x in prev},
        {a.letters(x["prompt"]) for x in prev},
    )
    r = {}
    with TemporaryDirectory(dir=s.W) as temp:
        with tarfile.open(DIR / "data.tar.bz2", "r|bz2") as tar:
            for member in tar:
                if member.name not in {"data/train.db", "data/dev.db"}:
                    continue
                dest = Path(temp, Path(member.name).name)
                assert member.isfile() and member.size < 300 << 20
                with dest.open("xb") as f:
                    shutil.copyfileobj(tar.extractfile(member), f)
                r[dest.stem] = dict(bytes=dest.stat().st_size, sha256=c.sha(dest))
        for part in ("train", "dev"):
            file = Path(temp, part + ".db").absolute()
            with closing(
                sqlite3.connect(file.as_uri() + "?mode=ro&immutable=1", uri=True)
            ) as db:
                db.execute("PRAGMA query_only=ON")
                if part == "train":
                    fit, traininfo, seen = partition(part, db)
                    print("train", traininfo["eligible"], flush=True)
                else:
                    dev, devinfo, _ = partition(part, db, seen, previous)
        selected = choose(dev)
    answers = []
    for row in selected:
        answers.append(dict(id=row["id"], line=row["line"], **row.pop("label")))
    lookup = sum(x["op"] == "lookup" for x in answers)
    files = {}
    for name, seq in (("fit", fit), ("sources", selected), ("reference", answers)):
        p = name + ".jsonl.gz"
        files[p] = c.rows(s.W / p, seq)
    s.finish(
        "admit",
        clock,
        b,
        files,
        original=r,
        training=traininfo,
        development=devinfo,
        selected=dict(
            n=len(answers),
            lookup=lookup,
            aggregate=len(answers) - lookup,
            operations=Counter(x["op"] for x in answers),
            tables=c.digest(",".join(x["rank"] for x in selected)),
        ),
        qualified=len(answers) - lookup >= 48 and lookup >= 32,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
