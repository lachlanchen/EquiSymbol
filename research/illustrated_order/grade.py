"""Join only after all physical answers have passed the dual-release check."""

from __future__ import annotations
from collections import Counter
import sys
import numpy as np

from research.visual_library import grade as former
from . import seal
from .produce import d, c, v, records
from .choose import history, vl

LANG = ("en", "zh")
DRAWS = 10_000
RESULT = d.E / "result.json"
LEDGER = d.W / "grades.jsonl.gz"


def keys(group, rows, freeze):
    with v.library() as book:
        if group == "prior":
            original = c.read(vl.E / "requests.json", history.LIB)
            refs = list(
                c.consume(
                    vl.SOURCE / "references.jsonl.gz", original["files"]["references"]
                )
            )
            for r, key in zip(rows, refs, strict=True):
                former.verify_key(book, r, key)
            return refs
        if group == "fresh":
            a, source, path, fn = d.OUT, freeze["source"], d.DATA, d.case
        else:
            a, source, path, fn = (
                history.SOURCE,
                seal.run.fit.prepare.ORIGINAL,
                history.DATA,
                history.case,
            )
        card = c.read(a, source)
        refs = list(
            c.consume(path / "references.jsonl.gz", card["files"]["references"])
        )
        for row, key in zip(rows, refs, strict=True):
            entry = book.lookup(row["title"])
            page, _ = v.table(book, entry)
            item = fn(entry, page, row["rank"])
            if (
                not isinstance(item, tuple)
                or item[1] != key
                or dict(**item[0], ordinal=row["ordinal"]) != row
            ):
                raise ValueError("Input or physical reference differs")
        return refs


def hit(value, r):
    return value is not None and v.normalized(value) == v.normalized(r["title"])


def check(emit, reference, allowed=True):
    if emit is None:
        return dict(
            ok=False,
            same=False,
            bag=False,
            stop="missing",
            empty=False,
            n=0,
            packet=None,
        )
    same = emit["marks"] == reference
    natural = emit["stop"] == "stop"
    return dict(
        ok=bool(same and natural and allowed),
        same=same,
        bag=Counter(emit["marks"]) == Counter(reference),
        stop=emit["stop"],
        empty=not emit["marks"] and natural,
        n=len(emit["marks"]),
        packet=emit["packet"],
    )


def old_head(row, record):
    title = record["title"]["record"]
    return title["valid"] and hit(title["text"], row)


def old(record, name, target, heading):
    here = record["views"][name]
    return check(here["answer"] if here else None, target, name != "actual" or heading)


def one(group, row, question, ref, i, actual, baseline, previous):
    heading = actual["explicit"]
    screen = heading["photo"]
    cpu_head = hit(screen["title"], row)
    if cpu_head:
        assert (
            heading["state"] == "opened" and row["images"]["clear"] == heading["page"]
        )
    predicted = actual["actual"]
    if predicted:
        predicted = predicted["answer"]
    accepted = not actual["delegate"]
    assert actual["question"] == question["question"] == baseline["question"]
    if group == "prior":
        key = ref["questions"][i]
        lang = LANG[int(key["zh"])]
        backward = int(key["variant"])
        goal = {"actual": key["marks"]}
    else:
        assert actual["question"] == previous["question"]
        lang = LANG[i // 2]
        backward = i % 2
        goal = {
            name: ref["originals"]["clear" if name == "actual" else name]
            for name in records.VIEWS
        }
        if backward:
            goal = {name: g[::-1] for name, g in goal.items()}
    result = {}
    for name, marks in goal.items():
        a = old(baseline, name, marks, old_head(row, baseline))
        if name == "actual":
            e = check(predicted, marks, cpu_head)
        if group == "prior":
            result[name] = dict(book=a, automatic=e if accepted else a)
            continue
        terminal = old_head(row, previous)
        p = old(previous, name, marks, terminal)
        cond = actual["conditional"][name]

        def local(k, entry=True):
            return check(cond[k] if cond else None, marks, entry)

        m = local("permuted", name != "actual" or terminal)
        s = local("selected", name != "actual" or terminal)
        if name != "actual":
            # Supplied page answers conditional on also opening the correct heading.
            e = local("selected", cpu_head)
        assert p["bag"] == m["bag"] and p["stop"] == m["stop"] and p["n"] == m["n"]
        cpu = {**e, "ok": bool(e["ok"] and accepted)}
        result[name] = dict(
            book=a,
            previous=p,
            reordered=m,
            selected=s,
            explicit=e,
            cpu=cpu,
            automatic=e if accepted else a,
        )
    return dict(
        language=lang,
        backward=backward,
        title=cpu_head,
        routed=accepted,
        direction=int(screen["reverse"]),
        state=heading["state"],
        book_title=old_head(row, baseline),
        earlier_title=old_head(row, previous) if previous else None,
        request=question["question"],
        answers=result,
    )


def family(group, row, ref, current, original, previous):
    assert current["source"] == records.identity(row)
    turns = [
        one(group, row, q, ref, i, now, old, prior)
        for i, (q, now, old, prior) in enumerate(
            zip(
                row["questions"],
                current["turns"],
                original["turns"],
                previous["turns"] if previous else [None] * 4,
                strict=True,
            )
        )
    ]
    assert len(turns) == 4 and {(t["language"], t["backward"]) for t in turns} == {
        (lang, b) for lang in LANG for b in (0, 1)
    }
    both = {}
    for arm in turns[0]["answers"]["actual"]:
        both[arm] = {}
        for name in turns[0]["answers"]:
            both[arm][name] = {
                lang: all(
                    t["answers"][name][arm]["ok"]
                    for t in turns
                    if t["language"] == lang
                )
                for lang in LANG
            }
    return dict(
        group=group if group != "prior" else row["pool"],
        rank=row["rank"],
        stages=ref.get("counts"),
        questions=turns,
        paired=both,
    )


def rates(rows, arm, view):
    return np.array([0.5 * sum(r["paired"][arm][view].values()) for r in rows])


def diff(a, b, ix):
    d = a - b
    assert ix.shape == (DRAWS, len(d))
    lo, hi = np.quantile(d[ix].mean(axis=1), [0.025, 0.975])
    return dict(
        n=len(d),
        mean=float(d.mean()),
        lo=float(lo),
        hi=float(hi),
        gains=int((d > 0).sum()),
        losses=int((d < 0).sum()),
    )


def totals(rows, old=False):
    questions = [t for r in rows for t in r["questions"]]
    count = len(rows)
    assert len(questions) == count * 4
    results = {}
    for k, views in rows[0]["paired"].items():
        results[k] = {}
        for key in views:
            turns = [t["answers"][key][k] for t in questions]
            both = {
                lang: sum(int(r["paired"][k][key][lang]) for r in rows) for lang in LANG
            }
            rate = float(rates(rows, k, key).mean())
            singles = {
                name: sum(t[name] for t in turns)
                for name in ("ok", "bag", "same", "empty", "n")
            }
            assert (
                sum(both.values()) == rate * (2 * count)
                or abs(sum(both.values()) - rate * (2 * count)) < 1e-9
            )
            results[k][key] = dict(
                pair=sum(both.values()),
                language=both,
                rate=rate,
                **singles,
                stops=Counter(t["stop"] for t in turns),
            )
    fields = (
        ["title", "book_title", "routed"]
        if old
        else ["title", "book_title", "routed", "earlier_title"]
    )
    points = {k: sum(t[k] for t in questions) for k in fields}
    points["by_language"] = {}
    for lang in LANG:
        values = [t for t in questions if t["language"] == lang]
        tmp = {k: sum(t[k] for t in values) for k in fields}
        if not old:
            tmp["direction"] = sum(t["direction"] == t["backward"] for t in values)
            tmp["direction_pairs"] = sum(
                all(
                    t["direction"] == t["backward"]
                    for t in row["questions"]
                    if t["language"] == lang
                )
                for row in rows
            )
        points["by_language"][lang] = tmp
    out = dict(
        n=count,
        pairs=count * 2,
        questions=count * 4,
        methods=results,
        recognition=points,
    )
    ix = np.random.Generator(np.random.PCG64(d.SEED)).integers(
        count, size=(DRAWS, count)
    )
    if old:
        out["paired"] = diff(
            rates(rows, "automatic", "actual"), rates(rows, "book", "actual"), ix
        )
    else:
        out["contrasts"] = {
            k: {
                name: diff(rates(rows, k, name), rates(rows, "previous", name), ix)
                for name in records.VIEWS
            }
            for k in ("reordered", "selected", "explicit", "cpu", "automatic")
        }
        out["captions"] = {
            k: diff(rates(rows, k, "clear"), rates(rows, k, "blind"), ix)
            for k in results
        }
        out["length"] = {
            size: dict(
                n=len(sample),
                actual=sum(int(round(2 * x)) for x in rates(sample, "cpu", "actual")),
                supplied=sum(
                    int(round(2 * x)) for x in rates(sample, "selected", "clear")
                ),
            )
            for size in sorted({r["stages"] for r in rows})
            if (sample := [r for r in rows if r["stages"] == size])
        }
    return out


def decision(groups):
    primary = groups["fresh"]
    m = primary["methods"]
    d = primary["contrasts"]
    checks = dict(
        reorder=d["reordered"]["clear"]["lo"] > 0,
        captions=primary["captions"]["cpu"]["lo"] > 0,
        empty=10 * m["selected"]["empty"]["empty"] >= 9 * primary["questions"],
    )
    for vname in ("actual", "move", "shorter"):
        checks[vname] = bool(
            m["cpu"][vname]["rate"] >= 0.5 and d["cpu"][vname]["lo"] > 0
        )
    for pool in ("word", "sign"):
        checks[pool] = groups[pool]["paired"]["lo"] > -0.05
    return dict(checks=checks, passed=all(checks.values()) and primary["n"] >= 64)


def grade(pin):
    clock = c.start()
    if LEDGER.exists() or RESULT.exists():
        raise FileExistsError(RESULT)
    frozen, info, items = seal.authorize(pin)
    records = []
    for name, (rows, controls, outputs) in items.items():
        expected = keys(name, rows, frozen)
        prev = controls.get("remove", [None] * len(rows))
        records.extend(
            family(name, *g)
            for g in zip(
                rows, expected, outputs, controls["original"], prev, strict=True
            )
        )
        print("validated", name, len(expected), flush=True)
    measurements = {
        name: totals(
            [r for r in records if r["group"] == name], name in ("sign", "word")
        )
        for name in ("fresh", "reused", "sign", "word")
    }
    rule = decision(measurements)
    assert measurements["reused"]["methods"]["previous"]["clear"]["ok"] == 62
    assert measurements["sign"]["methods"]["book"]["actual"]["pair"] == 134
    assert measurements["word"]["methods"]["book"]["actual"]["pair"] == 162
    print("counts", measurements["fresh"]["methods"]["cpu"], rule, flush=True)
    record = dict(
        freeze=pin,
        weights=info["weights"],
        bindings=c.pins([d.R / "grade.py", vl.R / "grade.py"]),
        panels=measurements,
        decision=rule,
        seed=d.SEED,
        draws=DRAWS,
        grades=c.rows(LEDGER, records),
        cost=c.cost(clock),
    )
    print("graded", c.save(RESULT, record), record["cost"], flush=True)


if __name__ == "__main__":
    grade(*sys.argv[1:])
