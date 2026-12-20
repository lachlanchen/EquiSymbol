"""Whole ordered replies, two questions per language on each photographed title."""

import sys
import numpy as np
from equisymbol.visual_dialogue import volume as v
from research.visual_dialogue import common as c
from research.visual_library import grade as former
from . import choose as d, capture as runner, records as log, pages, order


def single(row, q, turn, name, expected):
    if q["question"] != turn["question"]:
        raise ValueError("Changed question")
    title = turn["title"]["record"]
    hit = bool(
        title["valid"] and v.normalized(title["text"]) == v.normalized(row["title"])
    )
    item = turn["views"][name]
    actual = name == "actual"
    if (
        hit
        and actual
        and (
            turn["status"] != "opened" or item["input"]["rgb"] != row["images"]["clear"]
        )
    ):
        raise ValueError("Unexpected page in a correct lookup")
    if item is None:
        if not actual:
            raise ValueError("Missing control")
        return dict(
            ok=False, title=hit, stop="missing", count=0, sequence=None, equal=False
        )
    answer = item["answer"]
    marks = answer["marks"]
    same = marks == expected
    return dict(
        ok=bool((hit or not actual) and same and answer["stop"] == "stop"),
        title=hit,
        stop=answer["stop"],
        count=len(marks),
        sequence=c.digest(c.orjson.dumps(marks)),
        equal=same,
    )


def family(row, ref, item):
    retain = "pool" in row
    views = ("actual",) if retain else log.VIEWS
    answers = []
    for j, (q, turn) in enumerate(zip(row["questions"], item["turns"], strict=True)):
        if retain:
            address = ref["questions"][j]
            lang, rev = former.KEYS[address["zh"]], address["variant"]
        else:
            lang, rev = former.KEYS[j // 2], j % 2
            assert q["text"] == pages.ask(
                row["title"], row["rank"], lang, bool(rev), True
            )
        values = {}
        for name in views:
            if retain:
                goal = address["marks"]
            else:
                target = ref["originals"]["clear" if name == "actual" else name]
                goal = target[::-1] if rev else target
            values[name] = single(row, q, turn, name, goal)
        answers.append(dict(language=lang, reverse=rev, reply=values))
    assert len(answers) == 4
    paired = {}
    for lang in former.KEYS:
        turns = sorted(
            (s for s in answers if s["language"] == lang), key=lambda r: r["reverse"]
        )
        assert [r["reverse"] for r in turns] == [0, 1]
        both = {name: all(t["reply"][name]["ok"] for t in turns) for name in views}
        if not retain:
            both["joint"] = all(both[name] for name in ("clear", "shorter", "empty"))
        paired[lang] = both
    return dict(
        rank=row["rank"],
        group=row.get("pool", "new"),
        n=ref.get("counts"),
        paired=paired,
        turns=answers,
    )


def summary(rows):
    turns = [t for r in rows for t in r["turns"]]
    n = len(rows)
    if not n:
        return dict(n=0)
    counts = {}
    for name in rows[0]["paired"]["en"]:
        paired = sum(r["paired"][lang][name] for r in rows for lang in former.KEYS)
        v = dict(paired=paired, rate=paired / (2 * n))
        if name != "joint":
            singles = [t["reply"][name] for t in turns]
            v.update(
                right=sum(s["ok"] for s in singles),
                stops=sum(s["stop"] == "stop" for s in singles),
                blank=sum(s["stop"] == "stop" and s["count"] == 0 for s in singles),
                returned=sum(s["count"] for s in singles),
                issued=sum(s["stop"] != "missing" for s in singles),
                raw_equal=sum(s["equal"] for s in singles),
                by_turn={
                    lang + str(z): sum(
                        t["reply"][name]["ok"]
                        for t in turns
                        if t["language"] == lang and t["reverse"] == z
                    )
                    for lang in former.KEYS
                    for z in (0, 1)
                },
            )
        counts[name] = v
    return dict(
        n=n,
        q=len(turns),
        title=sum(t["reply"]["actual"]["title"] for t in turns),
        views=counts,
    )


def vector(group, name):
    return np.array(
        [sum(row["paired"][lang][name] for lang in former.KEYS) * 0.5 for row in group]
    )


def compare(diff, indices):
    boot = diff[indices].mean(1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        mean=float(diff.mean()),
        lo=float(lo),
        hi=float(hi),
        gains=int(sum(diff > 0)),
        losses=int(sum(diff < 0)),
    )


def pool(groups):
    n = len(groups["remove"])
    if n == 0:
        return dict(n=0)
    draws = np.random.Generator(np.random.PCG64(order.SEED)).integers(
        n, size=(10000, n)
    )
    views = groups["remove"][0]["paired"]["en"]
    contrasts = {}
    ids = [r["rank"] for r in groups["remove"]]
    if len(set(ids)) != n or not all(
        [r["rank"] for r in rows] == ids for rows in groups.values()
    ):
        raise ValueError("Unmatched families")
    for base in ("original", "whole"):
        contrasts[base] = {
            k: compare(vector(groups["remove"], k) - vector(groups[base], k), draws)
            for k in views
        }
    if "blind" in views:
        contrasts["captions"] = {
            k: compare(vector(g, "clear") - vector(g, "blind"), draws)
            for k, g in groups.items()
        }
    return dict(
        n=n,
        counts={a: summary(rows) for a, rows in groups.items()},
        contrasts=contrasts,
    )


def decision(results):
    x = results["new"]
    if not x["n"]:
        return dict(eligible=False, passed=False, removal=False)
    a = x["counts"]["remove"]
    scores = a["views"]
    gaps = x["contrasts"]
    tests = {
        k: scores[k]["rate"] >= 0.5 and gaps["original"][k]["lo"] > 0
        for k in ("actual", "move", "shorter")
    }
    tests.update(
        {
            k: results[k]["contrasts"]["original"]["actual"]["lo"] > -0.05
            for k in ("sign", "word")
        }
    )
    tests["empty"] = 10 * scores["empty"]["blank"] >= 9 * a["q"]
    tests["captions"] = gaps["captions"]["remove"]["lo"] > 0
    okay = all(tests.values()) and x["n"] >= 64
    return dict(
        eligible=x["n"] >= 64,
        checks=tests,
        passed=okay,
        removal=okay and gaps["whole"]["joint"]["lo"] > 0,
    )


def grade(pin, earlier):
    start = c.start()
    score = d.E / "result.json"
    if score.exists():
        raise FileExistsError(score)
    auth = c.read(log.SEAL, pin)
    files, rows, out = runner.restore(auth["inputs"], auth["replies"])
    if files != auth["bindings"] or len(rows) != auth["n"]:
        raise ValueError("Source or output changed")
    prior = c.read(former.SCORE, earlier)
    previous = c.read(former.capture.SEAL, prior["freeze"])
    assert auth["inputs"][1] == previous["fit"] and previous["requests"] == d.LIB
    source = c.read(d.SOURCE, auth["inputs"][0])
    refs = list(
        c.consume(d.DATA / "references.jsonl.gz", source["files"]["references"])
    )
    count = len(refs)
    with v.library() as book:
        for r, key in zip(rows[:count], refs, strict=True):
            table, _ = v.table(book, book.lookup(r["title"]))
            fresh = d.case(book.lookup(r["title"]), table, r["rank"])
            if isinstance(fresh, str) or fresh[1] != key:
                raise ValueError("Changed authentic source")
            assert dict(**fresh[0], ordinal=r["ordinal"]) == r
        old = c.read(d.old.E / "requests.json", d.LIB)
        for r, key in zip(
            rows[count:],
            c.consume(d.old.SOURCE / "references.jsonl.gz", old["files"]["references"]),
            strict=True,
        ):
            former.verify_key(book, r, key)
            refs.append(key)
    values = {
        a: [family(r, key, t) for r, key, t in zip(rows, refs, data, strict=True)]
        for a, data in out.items()
    }
    results = {
        k: pool(
            {a: [r for r in items if r["group"] == k] for a, items in values.items()}
        )
        for k in ("new", "sign", "word")
    }
    by_size = {
        str(n): {
            a: summary([r for r in items if r["n"] == n]) for a, items in values.items()
        }
        for n in range(3, 7)
    }
    checks = {
        k: results[k]["counts"]["original"]["views"]["actual"]["paired"]
        == prior["pools"][k]["counts"]["adapted"]["all"]["actual"]["paired"]
        for k in ("sign", "word")
    }
    receipt = c.rows(
        d.W / "scores.jsonl.gz",
        (dict(arm=a, **r) for a, data in values.items() for r in data),
    )
    result = dict(
        freeze=pin,
        prior=earlier,
        paired_replay=checks,
        bindings={**files, **c.pins((d.R / "grade.py", d.old.R / "grade.py"))},
        scores=receipt,
        seed=order.SEED,
        draws=10000,
        groups=results,
        by_length=by_size,
        decision=decision(results),
        cost=c.cost(start),
    )
    print(
        "assessed",
        c.save(score, result),
        result["decision"],
        result["cost"],
        flush=True,
    )


if __name__ == "__main__":
    grade(*sys.argv[1:])
