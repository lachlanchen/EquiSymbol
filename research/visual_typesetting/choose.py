"""Additional questions with a visibly missing row as a matched intervention."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

from equisymbol.visual_dialogue import ink, volume as v
from research.visual_dialogue import common as c
from research.inline_glyphs import choose as m
from research.visual_focus import choose as last


P = Path("research/visual_typesetting")
E = c.BASE / "visual-typesetting"
W = c.HOME / "visual-typesetting"
D = W / "requests"
SOURCE = E / "sources.json"
PROTO = "109416364f4e9f51ec59076e732770bdc5a5de2f87548c23372c5e3575d464bc"
PREVIOUS = "93079ba9ff07888b594eb23068116936f5b7f90e7061dac51033138f5183d208"
START = "c0f8baed0bce796e303ba294164cce32bacd0b84381031058ab9fa42bc2ed7bd"
SEED = 1200374
FORMS = ("full", "rotated", "absent")
LIMIT = 64


def pins():
    files = {
        **last.pins(),
        str(E / "protocol.md"): PROTO,
        str(last.SOURCE): PREVIOUS,
        str(m.SOURCE): START,
        **c.pins([P / "choose.py"]),
    }
    c.verify(files)
    return files


def rank(*args):
    return c.digest(("typesetting/1200374/" + "/".join(map(str, args))).encode())


def removal(row, q):
    options = [p["address"] for p in q["pieces"]]
    return min(options, key=lambda j: rank("absent", row["rank"], q["variant"], j))


def withdraw(table, slot):
    if not 1 <= slot <= len(table.rows):
        raise ValueError("Not a visible address")
    return v.Table(table.title, table.rows[: slot - 1] + table.rows[slot:])


def view(book, row):
    table, _ = v.table(book, book.lookup(row["title"]))
    assert row["rows"] == [x.ink.digest for x in table.rows]
    hidden = [removal(row, q) for q in row["questions"]]
    tables = {j: withdraw(table, j) for j in set(hidden)}
    return dict(
        m.project(row),
        removed=hidden,
        missing={str(j): ink.visual_hash(p.render()[0]) for j, p in tables.items()},
        rotated=ink.visual_hash(table.rotated().render()[0]),
    )


def reserve():
    previous = m.source(START, "fit")
    heads, families, marks = last.guide.exclusions()
    for row in last.guide.inputs(last.PRIOR) + last.fresh(PREVIOUS):
        families.add(row["family"])
        heads.add(c.identity(row["title"]))
        marks.update(row["rows"])
    included = []
    skipped = {}
    alphabet = m.Alphabet.qwen(m.lexicon().alphabet.spelling)
    _, entries = last.candidates()
    groups = {
        k: sorted([(rank(k, t), t) for _, t in pool], reverse=True)
        for k, pool in entries.items()
    }
    pool_start = dict(
        heads=len(heads), families=len(families), forbidden_row_hashes=len(marks)
    )
    with v.library() as book:
        for name in m.DOMAINS:
            kinds = ("sign",) if name == "sign" else tuple(m.old.KINDS)
            selected = 0
            skips = Counter()
            while selected < LIMIT and any(groups[k] for k in kinds):
                for k in kinds:
                    while selected < LIMIT and groups[k]:
                        rk, key = groups[k].pop()
                        page = book.lookup(key)
                        if c.identity(page.head) in heads or page.group in families:
                            skips["previous"] += 1
                            continue
                        r = m.record(
                            book, page, rk, name, k, alphabet, True, marks, skips
                        )
                        if r is None:
                            continue
                        heads.add(c.identity(r["title"]))
                        families.add(r["family"])
                        marks.update(r["drawings"])
                        included.append(r)
                        selected += 1
                        break
            print("screen", name, selected, skips, flush=True)
            skipped[name] = skips
            if selected < 48:
                raise ValueError("Insufficient families")
        source = [view(book, row) for row in included]
    qset = {q["question"] for row in included for q in row["questions"]}
    assert len(qset) == len(included) * 6
    assert len(previous) == 3072 and not qset.intersection(
        q["question"] for row in previous for q in row["questions"]
    )
    return previous, included, source, skipped, pool_start


def build(pin):
    clock = c.start()
    if PROTO != pin or D.exists() or SOURCE.exists():
        raise ValueError("Unexpected protocol or previous release")
    files = pins()
    train, review, inputs, skipped, earlier = reserve()
    W.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=W) as tmp:
        dest = Path(tmp) / "registered"
        dest.mkdir()
        data = {
            k: c.rows(dest / (k + ".jsonl.gz"), rows)
            for k, rows in (("sources", inputs), ("key", review))
        }
        c.verify(files)
        dest.rename(D)
    rec = dict(
        bindings=files,
        files=data,
        exclusion=earlier,
        skipped=skipped,
        fit=m.census(train),
        review=m.census(review),
        cost=c.cost(clock),
    )
    print("enrolled", c.save(SOURCE, rec), rec["review"], rec["cost"])


def inputs(pin):
    doc = c.read(SOURCE, pin)
    if doc["bindings"] != pins():
        raise ValueError("Changed roster")
    rows = list(c.consume(D / "sources.jsonl.gz", doc["files"]["sources"]))
    assert c.digest(c.orjson.dumps([r["rank"] for r in rows])) == doc["review"]["order"]
    return rows


if __name__ == "__main__":
    build(*sys.argv[1:])
