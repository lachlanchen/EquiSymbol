"""Recount matched supplements from every ground-truth trace and the sealed output records."""

from collections import defaultdict, Counter
import math
import sys
import numpy as np
from research.printed_lines.verify import anchors, locate
from research.paper_on_desk import verify as v
from research.scientific_reading import papers
from . import study as s, grade as g
from .study import c


def recount(row, record, qs, truth, mode, positions, locator, tally):
    j = row["number"]
    score = row["grades"][mode]
    ind = score["answers"]
    assert c.digest(truth["question_id"]) == qs[j]["key"] == row["question"]
    sources = []
    for ans, obs in zip(truth["answers"], ind, strict=True):
        page = set()
        field = set()
        for text, annotation in zip(
            filter(bool, ans["answer"]["evidence"]), obs["audit"], strict=True
        ):
            if mode == "strict":
                p0, f0 = v.verify_map(text, annotation, positions, record["regions"])
            else:
                p0, f0 = anchors(text, annotation, locator, record["regions"])
            assert f0 == annotation["sites"]
            page.update(p0)
            field.update(f0)
            tally[mode + "_checks"] += 1
        assert sorted(field) == obs["sites"] and sorted(page) == obs["pages"]
        sources.append((v.answer(ans["answer"]), page, field))
    assert any(pages for _, pages, _ in sources) == score["mapped"]
    cyclic = (*range(j + 1, len(qs)), *range(j))
    donor = next(
        (
            i
            for i in cyclic
            if papers.clean(qs[i]["body"]) != papers.clean(qs[j]["body"])
        ),
        None,
    )
    assert donor == score["donor"]
    expected = set(g.ALL)
    if donor is not None:
        expected.update(("match/displaced", "link/displaced"))
    assert set(score["methods"]) == expected
    for key, stats in score["methods"].items():
        arm, _, suffix = key.partition("/")
        i = donor if suffix else j
        question = record["requests"][i] if record["requests"] else {}
        trial = question.get("arms", {}).get(arm, {})
        candidate = sorted(
            trial.get("order", ()), key=lambda v: (-v["score"], v["location"])
        )
        order = [k["location"] for k in candidate]
        visited = tuple(dict.fromkeys(record["regions"][k]["page"] for k in order))
        for upto in (1, 5):
            assert (
                int(any(set(order[:upto]) & a[2] for a in sources))
                == stats[f"hit{upto}"]
            )
            assert (
                int(any(set(visited[:upto]) & a[1] for a in sources))
                == stats[f"page{upto}"]
            )
        if suffix:
            continue
        ans = trial.get("packet", {}).get("reply")
        answer = ans["proposed"]["text"] if ans else ""
        assert bool(answer and answer.strip()) == stats["valid"]
        for prefix in ("", "joint_"):
            vals = [
                v.agree(answer, answer0)
                for answer0, pages, fields in sources
                if not prefix or (order and order[0] in fields)
            ]
            for k, metric in enumerate(("exact", "f1")):
                assert stats[prefix + metric] == max(
                    (pair[k] for pair in vals), default=0
                )
        tally["answer_scores"] += 1


def measure(rows, report, mode, stats):
    formatted = [dict(id=m["id"], **m["grades"][mode]) for m in rows]
    for sub, k in (
        (formatted, "all"),
        ([x for x in formatted if x["mapped"]], "on_page"),
    ):
        v.group_report(
            dict(
                questions=len(sub),
                papers=len(set(j["id"] for j in sub)),
                methods=report[k],
            ),
            sub,
        )
    assert report["located"] == len(sub) and report["located_papers"] == len(
        set(j["id"] for j in sub)
    )
    limit = 0.0
    for key, details in report["compare"].items():
        a, b = key.split("-")
        matched = defaultdict(list)
        for r in formatted:
            j = r["methods"]
            if b in j and a in j:
                matched[r["id"]].append((j[a], j[b]))
        count = len(matched)
        if not count:
            assert all(e["pairs"] == 0 for e in details.values())
            continue
        draws = np.random.default_rng(30270115).choice(count, size=(10000, count))
        freq = (
            np.asarray([np.bincount(x, minlength=count) for x in draws], dtype=float)
            / count
        )
        for name, entry in details.items():
            change = [
                [float(x[name]) - float(y[name]) for x, y in pairs]
                for pairs in matched.values()
            ]
            macro = [math.fsum(vals) / len(vals) for vals in change]
            assert entry["papers"] == count and entry["pairs"] == sum(map(len, change))
            assert entry["gains"] == sum(d > 0 for p in change for d in p) and entry[
                "losses"
            ] == sum(d < 0 for p in change for d in p)
            ci = np.percentile(freq @ macro, [2.5, 97.5])
            limit = max(
                limit,
                abs(math.fsum(macro) / count - entry["delta"]),
                float(max(abs(ci - entry["ci"]))),
            )
            stats["intervals"] += 1
    assert limit < 2e-13
    return limit


def main(pin):
    t, b = s.begin(
        "check",
        c.check(s.path("result"), pin),
        s.R / "verify.py",
        s.R / "grade.py",
        "research/printed_lines/verify.py",
        "research/paper_on_desk/verify.py",
    )
    result = s.read("result", pin)
    read = g.checked(result["seal"])
    assert result["weights"] == read["weights"]
    original = papers.original("dev")[1]
    ledger = iter(s.rows(result, g.CREDIT))
    stats = Counter()
    values = []
    for (case, path, qs, rec), geom in zip(
        g.corpus(read), s.rows(result, g.MAPPING), strict=True
    ):
        assert case["id"] == geom["id"]
        planes = geom["planes"]
        locator = locate(planes)
        for n, truth in enumerate(original[case["arxiv"]]["qas"]):
            row = next(ledger)
            assert row["id"] == case["id"] and row["number"] == n
            for mode in ("strict", "anchor"):
                recount(row, rec, qs, truth, mode, planes, locator, stats)
            values.append(row)
    assert next(ledger, None) is None and len(values) == 198
    checks = [
        measure(values, result["groups"][mode], mode, stats)
        for mode in ("strict", "anchor")
    ]
    summary = result["groups"]["anchor"]
    pairs = summary["compare"]["link-match"]

    def lower(entry):
        x = entry["ci"][0]
        return -math.inf if x is None else x

    trial = result["decision"]
    assert trial["qualified"] == (
        summary["located_papers"] >= 40
        and lower(pairs["hit5"]) > 0
        and lower(pairs["hit1"]) >= -0.02
        and lower(pairs["joint_exact"]) >= -0.02
        and lower(summary["compare"]["link-link/displaced"]["hit5"]) > 0
    )
    assert trial["training"] == (lower(summary["compare"]["link-erase"]["hit5"]) > 0)
    assert stats["answer_scores"] == 198 * 6 * 2
    s.finish(
        "check",
        t,
        b,
        result=pin,
        checked=stats,
        peak_error=max(checks),
        verified=True,
        decision=trial,
    )


if __name__ == "__main__":
    main(sys.argv[1])
