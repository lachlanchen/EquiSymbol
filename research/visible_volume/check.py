"""Recompute grades from the raw writer and page addresses. Use document weights directly."""

from collections import Counter, defaultdict
from statistics import fmean
from ast import literal_eval
import unicodedata
import sys
import numpy as np
from . import study as s
from .study import c, d


def norm(v):
    return " ".join(unicodedata.normalize("NFKC", v or "").casefold().split())


def recount(frozen):
    report = s.read("rank", frozen["rank"])
    native = {
        x["row"]: x for g in c.consume(s.RANKS, report["ranks"]) for x in g["queries"]
    }
    prior = {
        x["row"]: x["results"] for x in d.rows(d.read("rank", s.ORDER), "order.gz")
    }
    records = {x["row"]: x for x in c.consume(s.RESPONSES, frozen["rows"])}
    assert records.keys() == native.keys() == prior.keys()
    official = c.read(d.V2_FILE, d.V2)
    for group in s.sources():
        size = group["count"]
        for q in group["questions"]:
            i = q["row"]
            gold = official[i]
            (p,) = set(literal_eval(gold["evidence_pages"]))
            truth = norm(gold["answer"])
            x = records[i]
            choices = {}
            for k in ("match", "bm25"):
                hits = native[i]["ranks"][k]
                choices[k] = [
                    h["page"]
                    for h in sorted(hits, key=lambda w: (-w["score"], w["page"]))
                ]
            for k in ("full", "typed"):
                choices[k] = prior[i][k]["order"]
            choices["displaced"] = []
            if choices["match"]:
                next_page = choices["match"][0] + size // 2
                choices["displaced"].append(
                    next_page if next_page <= size else next_page - size
                )
            grades = {}
            for k, items in choices.items():
                first = next(iter(items), None)
                assert first == x["pages"][k]
                answer = (
                    x["replies"][x["pixels"][str(first)]]["reading"]["reply"]
                    if first
                    else None
                )
                done = bool(
                    answer and answer["ids"] and answer["ids"][-1] in (151645, 151643)
                )
                hit = done and bool(truth) and norm(answer["text"]) == truth
                grades[k] = dict(
                    one=first == p,
                    five=p in items[:5],
                    exact=hit,
                    joint=hit and p == first,
                    complete=done,
                )
            yield dict(
                row=i,
                group=group["group"],
                valid=1 <= p <= size,
                browser=group["bytes"] <= 16 * 1024**2,
                items=grades,
            )


def check(rows, result):
    docs = defaultdict(list)
    for r in rows:
        docs[r["group"]].append(r["items"])
    assert len(rows) == 112 and len(docs) == 64
    for kind, sub in (
        ("all", rows),
        ("browser", [r for r in rows if r["browser"]]),
        ("beyond", [r for r in rows if not r["browser"]]),
    ):
        for key, table in result[kind].items():
            counts = Counter()
            for r in sub:
                counts.update(r["items"][key])
            assert all(counts[k] == n for k, n in table.items())
    draws = np.random.default_rng(20270105).choice(len(docs), size=(10000, len(docs)))
    weights = np.array(
        [np.bincount(a, minlength=len(docs)) for a in draws], float
    ) / len(docs)
    stats = {}
    for contrast, pair in result["intervals"].items():
        other, measure = contrast.split("_")
        scores = []
        changes = []
        for g in sorted(docs):
            vector = [
                int(v["match"][measure]) - int(v[other][measure]) for v in docs[g]
            ]
            scores.append(fmean(vector))
            changes.extend(vector)
        assert changes.count(1) == pair["gain"] and changes.count(-1) == pair["loss"]
        assert (
            abs(fmean(scores) - pair["documents"]) < 1e-12
            and abs(fmean(changes) - pair["requests"]) < 1e-12
        )
        bounds = np.percentile(weights @ scores, [2.5, 97.5])
        assert np.max(np.abs(bounds - pair["ci"])) < 1.0e-12
        stats[contrast] = bounds[0] > 0
    assert len(stats) == 7
    table = result["all"]
    opt = (
        table["match"]["five"] >= 68
        and table["match"]["one"] >= 40
        and stats["full_five"]
    )
    auto = (
        opt
        and stats["full_joint"]
        and stats["displaced_exact"]
        and table["match"]["joint"] >= table["typed"]["joint"] / 2
    )
    assert dict(auto=auto, suggest=opt) == result["decision"]


def main(pin):
    t, b = s.start(
        "verification",
        s.R / "check.py",
        s.R / "grade.py",
        s.file("rank"),
        s.file("answers"),
        s.file("result"),
        s.file("freeze"),
    )
    result = s.read("result", pin)
    freeze = s.read("freeze", result["freeze"])
    actual = list(recount(freeze))
    assert actual == list(c.consume(s.SCORES, result["rows"]))
    check(actual, result)
    s.end(
        "verification",
        t,
        b,
        result=pin,
        requests=112,
        documents=64,
        conditions=560,
        intervals=7,
        decision=result["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
