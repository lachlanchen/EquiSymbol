"""Read annotations only after both uses of the pages have closed."""

from collections import Counter
import sys
from research.follow_ink import closure as prior
from .study import ARMS, E, W, R, c, pages, begin, close, plan
from . import metrics, closure, sources, generate


def receipts(bank):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(sources.download.corpus("test"))
    columns = ["key", "entities.date", "entities.total"]
    linked = {}
    recorded = 0
    for batch in pf.iter_batches(batch_size=16, columns=columns, use_threads=False):
        for row in batch.to_pylist():
            labels = row["entities"] or {}
            linked[recorded] = (
                c.digest(str(row["key"])),
                [[labels.get(k)] for k in sources.COLS],
            )
            recorded += 1
    if len(linked) != pf.metadata.num_rows:
        raise ValueError("Missing receipt references")
    result = {}
    for pair in bank.src["panel"]:
        if pair["topic"] == "form":
            for img in pair["images"]:
                key, values = linked[img["ordinal"]]
                if key != img["key"]:
                    raise ValueError("Wrong photograph")
                result[key] = values
    if len(result) != 358:
        raise ValueError("Incomplete pairing")
    return result


def articles(bank):
    src = bank.src
    docs = prior.g.project.material(src, "panel")
    addresses = prior.g.project.material(src, "references")
    result = {}
    for doc, loc in zip(docs, addresses, strict=True):
        if doc["key"] != loc["key"] or doc["key"] in result:
            raise ValueError("Incorrect source order")
        values = []
        for sites in loc["sites"]:
            if not sites or not all(0 <= a < b <= len(doc["page"]) for a, b in sites):
                raise ValueError("Wrong span location")
            values.append([doc["page"][a:b] for a, b in sites])
        if len(values) != 2:
            raise ValueError("Missing question")
        result[doc["key"]] = (tuple(q["id"] for q in doc["questions"]), values)
    if len(result) != 338:
        raise ValueError("Incomplete language roster")
    return result


def gold(pin, earlier):
    """No corpus text or individual labels enter the public receipt."""
    bank, arms = closure.authenticated(pin)
    old, _ = prior.authenticated(earlier)
    if old.meta["sources"] != sources.PARAGRAPHS:
        raise ValueError("The two studies must use the same pages")
    form, docs = receipts(bank), articles(old)
    assigned = {}
    for group in bank.src["panel"]:
        original = []
        for img in group["images"]:
            if group["topic"] == "form":
                values = form[img["key"]]
            else:
                qs, values = docs[img["key"]]
                if list(qs) != img["questions"]:
                    raise ValueError("Question order changed")
            original.append(values)
        who = (group["key"], group["lang"])
        if who in assigned:
            raise ValueError("Repeated presentation")
        assigned[who] = metrics.keys(original)
    return bank, arms, assigned


def all_answers(bank, meta):
    out = {}
    for arm in ARMS:
        name = generate.FILES[0]
        cases = list(c.consume(W / "replies" / arm / name, meta[arm]["files"][name]))
        cases.sort(key=lambda x: x["row"])
        current = []
        for req, answer in zip(bank.rows, cases, strict=True):
            if any(
                answer[k] != v
                for k, v in generate.identity(req, answer["batch"]).items()
            ):
                raise ValueError("Broken address")
            current.append(answer["record"])
        out[arm] = current
    return out


def compare(presentations, replies, refs):
    rows = []
    seen = set()
    for i, group in enumerate(presentations):
        key = group["key"], group["lang"]
        if key in seen:
            raise ValueError("Repeated original")
        seen.add(key)
        target = refs[key]
        scores = {
            k: metrics.eight(v[8 * i : 8 * i + 8], target) for k, v in replies.items()
        }
        rows.append(
            dict(
                key=key[0],
                lang=key[1],
                topic=group["topic"],
                distinct=metrics.unambiguous(target),
                complete=all(target),
                scores=scores,
            )
        )
    if not rows or any(len(v) != 8 * len(rows) for v in replies.values()):
        raise ValueError("Partial response roster")
    return rows


def transitions(grades, a, b):
    out = Counter()
    first = {}
    for r in grades:
        prev, now = (r["scores"][k]["correct"] for k in (a, b))
        flag = ("kept" if now else "loss") if prev else ("gain" if now else "neither")
        key = r["topic"] + "/" + r["lang"] + "/" + flag
        out[key] += 1
        first.setdefault(key, r["key"])
    return dict(counts=out, first=first)


def run(pin, earlier):
    tick = begin("result")
    code = plan(
        R / "grade.py",
        R / "metrics.py",
        R / "messages.py",
        R / "closure.py",
        pages.R / "closure.py",
    )
    bank, meta, refs = gold(pin, earlier)
    answers = all_answers(bank, meta)
    grades = compare(bank.src["panel"], answers, refs)
    table = metrics.measure(grades)
    chosen = metrics.choose(table)
    changes = {
        b + "-" + a: transitions(grades, a, b)
        for j, b in enumerate(ARMS)
        for a in ARMS[:j]
    }
    artifact = c.rows(E / "grades.jsonl.gz", grades)
    if list(c.consume(E / "grades.jsonl.gz", artifact)) != grades:
        raise ArithmeticError("Published grades changed")
    print(chosen, flush=True)
    close(
        "result",
        tick,
        bindings=code,
        freeze=pin,
        prior=earlier,
        n=len(grades),
        rows=artifact,
        transitions=changes,
        table=table,
        decision=chosen,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
