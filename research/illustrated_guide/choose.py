"""Reserve fresh families on visible, addressable entries. Answer bytes stay private."""

from collections import Counter
from pathlib import Path
import csv
import re
import sys
from tempfile import TemporaryDirectory

from equisymbol.visual_dialogue import volume as v, ink
from research.visual_dialogue import common as c
from research.visual_library import choose as vl
from research.script_history import choose as history
from . import spec

R = Path("research/illustrated_guide")
E = c.BASE / "illustrated-guide"
W = c.HOME / "illustrated-guide"
DATA = W / "sources"
SOURCE = E / "sources.json"
PLAN = "28d7e2a16a5054794cfc851d169ef551fef6bd231e48854c172a2afeaeeb28b6"
BANK = "31f37f57be6e43600264d4f9030c3d5aedb754e66d2f00e6f72585f7a6f556f7"
EARLIER = "54d0ace281225cb442fd5c48a1d542df6d2dff044a8f819a2632a17a3d5cd953"
EXAMPLES = tuple(
    c.BASE / "answer-choice" / (s + ".tsv") for s in ("instruction", "transfer")
)


def pins():
    result = {
        **history.pins(),
        str(history.SOURCE): EARLIER,
        str(E / "protocol.md"): PLAN,
        str(E / "selection.md"): BANK,
        **c.pins([R / "spec.py", R / "choose.py", *EXAMPLES]),
    }
    c.verify(result)
    return result


def exclusions():
    heads, families, marks = history.block()
    for row in history.inputs(EARLIER):
        heads.add(c.identity(row["title"]))
        families.add(row["family"])
        marks.update(row["rows"])
    heads.add(c.identity("山"))
    for p in EXAMPLES:
        with p.open() as f:
            for row in csv.DictReader(f, delimiter="\t"):
                heads.add(c.identity(row["subject"]))
    return heads, families, marks


def candidates():
    book = {"sign": [], "word": []}
    for j, (key, page) in enumerate(vl.scan(v.CATALOGUE)):
        if v.han(page.head) and len(v.pictures(page)) >= 2:
            pool = "sign"
        elif re.fullmatch("[A-Za-z*-]{1,26}", page.head) and re.search(
            "[A-Za-z]", page.head
        ):
            fields = {k for k, _ in v.facts(page)}
            if not fields.intersection(("origin", "source form", "root form", "entry")):
                continue
            if len(fields.intersection(spec.FIELDS["word"])) < 3:
                continue
            pool = "word"
        else:
            continue
        book[pool].append((spec.rank(key), key))
    assert j + 1 == 484756
    return book


def eligible(table, pool, seq):
    if len(seq) < 3:
        return "short"
    if any(len(x.addresses) != 1 for x in table.rows):
        return "aliased"
    names = {table.rows[j].field for j in seq}
    if len(names) != len(seq):
        return "repeated"
    if pool == "sign":
        if len(names.intersection(v.STAGES)) < 2 or not names.difference(v.STAGES):
            return "illustration"
    elif not names.intersection(("origin", "source form", "root form", "entry")):
        return "etymology"
    return None


def question(pool, head, key, table, task, index, lang, review):
    f = table.rows[index].field if task == "specific" else None
    text = spec.ask(head, key, pool, task, f, lang, review)
    q = dict(
        text=text,
        serif=review,
        task=task,
        lang=lang,
        damage=1 + spec.pick(f"camera/{task}/{lang}/{key}", 31)
        if review or spec.pick(f"noise/{task}/{key}", 4) == 0
        else 0,
    )
    return q


def case(page, table, pool, key, seq):
    single, pair = spec.requested(key, seq)
    targets = {}
    qs = []
    for lang in ("en", "zh"):
        for task in ("broad", "specific", "intervention"):
            q = question(pool, page.head, key, table, task, single, lang, True)
            if not ink.supported(q["text"], True):
                raise ValueError("Unsupported photo")
            q["question"] = ink.visual_hash(vl.student_photo(q))
            chosen = {"broad": seq, "specific": [single], "intervention": pair}[task]
            row = []
            for j in chosen:
                slot = table.rows[j]
                row.append(
                    dict(
                        mark=slot.ink.digest,
                        field=slot.field,
                        source=slot.addresses[0],
                        text=spec.label(pool, slot.field, lang),
                    )
                )
            if task == "intervention":
                q["supplied"] = [x["mark"] for x in row]
            targets[len(qs)] = row
            qs.append(q)
    assert len({q["question"] for q in qs}) == 6
    images = [history.photograph(proof, "clear") for proof in (table, table.rotated())]
    assert images[0] != images[1]
    return dict(
        title=page.head,
        rank=key,
        family=page.group,
        pool=pool,
        questions=qs,
        images=images,
        rows=[s.ink.digest for s in table.rows],
    ), dict(rank=key, targets=list(targets.values()))


def collect():
    heads, families, marks = exclusions()
    options = candidates()
    print("raw", {k: len(rows) for k, rows in options.items()}, flush=True)
    source = []
    refs = []
    stats = {}
    with v.library() as b:
        for pool in ("sign", "word"):
            tally = Counter()
            n = 0
            for key, k in sorted(options[pool]):
                if n == 64:
                    break
                page = b.lookup(k)
                if c.identity(page.head) in heads or page.group in families:
                    tally["previous"] += 1
                    continue
                try:
                    table, _ = v.table(b, page)
                    seq = spec.positions(pool, table)
                    reason = eligible(table, pool, seq)
                    if reason:
                        tally[reason] += 1
                        continue
                    drawings = {x.ink.digest for x in table.rows if x.field in v.STAGES}
                    if drawings.intersection(marks):
                        tally["prior picture"] += 1
                        continue
                    row, labels = case(page, table, pool, key, seq)
                except ValueError as ex:
                    if not str(ex).startswith(
                        (
                            "No ink",
                            "No visible glyph",
                            "Use more compact",
                            "A page has one",
                            "Cluster beginning",
                            "Use a shorter glyph",
                            "Unsupported photo",
                        )
                    ):
                        raise
                    tally["print"] += 1
                    continue
                heads.add(c.identity(row["title"]))
                families.add(row["family"])
                marks.update(drawings)
                source.append(row)
                refs.append(labels)
                n += 1
            stats[pool] = dict(
                eligible=n,
                raw=len(options[pool]),
                excluded=tally,
                not_inspected=len(options[pool]) - sum(tally.values()) - n,
                sizes=Counter(
                    len(y["targets"][0])
                    for x, y in zip(source, refs, strict=True)
                    if x["pool"] == pool
                ),
            )
    assert len({x["family"] for x in source}) == len(source)
    return source, refs, stats


def build(plan):
    clock = c.start()
    if DATA.exists() or SOURCE.exists() or plan != PLAN:
        raise ValueError("Invalid reservation")
    files = pins()
    rows, refs, stats = collect()
    W.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=W) as tmp:
        p = Path(tmp) / "sources"
        p.mkdir()
        proofs = {
            key: c.rows(p / (key + ".jsonl.gz"), seq)
            for key, seq in [("inputs", rows), ("references", refs)]
        }
        c.verify(files)
        p.rename(DATA)
    result = dict(
        bindings=files,
        files=proofs,
        stats=stats,
        qualified=len(rows) == 128,
        cost=c.cost(clock),
        order=c.digest(c.orjson.dumps([x["rank"] for x in rows])),
    )
    print("sealed", c.save(SOURCE, result), result["stats"], result["cost"])


def inputs(pin):
    record = c.read(SOURCE, pin)
    if record["bindings"] != pins() or not record["qualified"]:
        raise ValueError("Invalid source")
    rows = list(c.consume(DATA / "inputs.jsonl.gz", record["files"]["inputs"]))
    assert (
        len(rows) == 128
        and c.digest(c.orjson.dumps([x["rank"] for x in rows])) == record["order"]
    )
    return rows


if __name__ == "__main__":
    build(*sys.argv[1:])
