"""Join the published development numbers only after the conversation freeze."""

from collections import Counter
import sys
import numpy as np
from . import data, study as s, seal
from .study import c
from equisymbol import amount_calculation as amt


def cases(pin):
    closed = s.read("freeze", pin)
    raw, fit, roster, actual = seal.collection(closed["raw"])
    assert closed["fit"] == raw["fit"] and closed["panel"] == fit["panel"]
    published, digest = data.entries("dev")
    panel = s.read("panel", fit["panel"])
    assert digest == panel["dev"] and panel["roster"] == c.sha(s.ledger("source"))
    original = {r["id"]: r for r in published}
    assert len(original) == len(published)
    for i, x in enumerate(roster):
        ref = original[x["key"]]
        assert data.address(ref) == {
            k: v for k, v in x.items() if k not in ("size", "source")
        }
        answers = [str(v) for v in ref["annotation"]["exe_ans_list"]]
        assert len(x["questions"]) == len(answers)
        by = {r["arm"]: r for r in actual[3 * i : 3 * i + 3]}
        assert set(by) == set(s.ARM)
        assert all(
            r["index"] == i
            and r["source"] == x["source"]
            and len(r["turns"]) == len(answers)
            for r in by.values()
        )
        yield i, x, answers, by


def surface(turn):
    reply = turn["reply"]
    return reply["text"] if reply["stop"] in ("eos", "complete") else None


def evaluate(i, item, targets, by):
    ledgers = {}
    for mode in s.ARM:
        turns = by[mode]["turns"]
        records = []
        for j, (target, turn) in enumerate(zip(targets, turns, strict=True)):
            plan = turn["plan"]
            calculated = bool(plan and plan["program"])
            answer = surface(turn)
            correct = amt.good(answer, target)
            kind = None
            if calculated:
                selected = plan["program"]
                left, right = [v - 1 for v in selected["turns"]]
                valid = records[left]["correct"] and records[right]["correct"]
                ideal = amt.execute(plan["action"], targets[:j])
                oracle = bool(ideal and amt.good(ideal["result"], target))
                kind = dict(
                    used_correct=valid,
                    correct_from_original=oracle,
                    positions=selected["turns"],
                    operation=selected["operation"],
                )
            records.append(
                dict(
                    correct=correct,
                    program=kind,
                    branch=plan["decision"] if plan else "always",
                    ns=turn["ns"],
                    stop=turn["reply"]["stop"],
                )
            )
        ledgers[mode] = dict(joules=by[mode]["joules"], turns=records)
    return dict(index=i, source=item["source"], arms=ledgers)


def summary(table, m):
    rows = [x["arms"][m]["turns"] for x in table]
    all_ = [u for row in rows for u in row]
    later = [u for row in rows for u in row[1:]]
    paid = [u for u in all_ if u["program"] is not None]

    def code(r):
        v = r["program"]
        return "".join(
            "1" if x else "0"
            for x in (v["used_correct"], v["correct_from_original"], r["correct"])
        )

    return dict(
        n=len(all_),
        later=len(later),
        correct=sum(u["correct"] for u in all_),
        after_one=sum(u["correct"] for u in later),
        first=sum(u[0]["correct"] for u in rows),
        solved=sum(all(u["correct"] for u in row) for row in rows),
        programs=len(paid),
        by_operands=dict(Counter(code(u) for u in paid)),
        paid_correct=sum(u["correct"] for u in paid),
        writer=len(all_) - len(paid),
        ns=sum(u["ns"] for u in all_),
        family=sum(sum(q["correct"] for q in row[1:]) / (len(row) - 1) for row in rows)
        / len(rows),
        board_joules=sum(x["arms"][m]["joules"] for x in table),
        stops=dict(Counter(u["stop"] for u in all_)),
        decisions=dict(Counter(u["branch"] for u in all_)),
    )


def effects(row, by, m, base):
    local = Counter()
    a, b = (row["arms"][k]["turns"] for k in (m, base))
    equal = True
    for j, (x, y) in enumerate(zip(a, b, strict=True)):
        p, q = (by[k]["turns"][j]["reply"] for k in (m, base))
        # The prompt contains visible strings. The calculator additionally
        # requires the stop condition to pass for previous amounts.
        if equal:
            group = "at_substitution" if x["program"] or y["program"] else "same_writer"
        else:
            group = "downstream"
        effect = (
            "plus"
            if x["correct"] and not y["correct"]
            else "minus"
            if y["correct"] and not x["correct"]
            else "tie"
        )
        local[group + "_" + effect] += 1
        if (p["text"], p["stop"] != "limit") != (q["text"], q["stop"] != "limit"):
            local[group + "_change"] += 1
            equal = False
    return local


def score(samples, rows, m, n):
    v = []
    count = Counter()
    for rec, (_, _, _, by) in zip(rows, samples, strict=True):
        count.update(effects(rec, by, m, n))
        a, b = (rec["arms"][k]["turns"][1:] for k in (m, n))
        v.append(
            sum(x["correct"] - y["correct"] for x, y in zip(a, b, strict=True)) / len(a)
        )
    N = len(v)
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    draws = np.array(v)[rng.integers(N, size=(10000, N))].mean(1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return dict(
        estimate=float(np.mean(v)), ci=[float(low), float(high)], events=dict(count)
    )


def report(pin):
    closed = s.read("freeze", pin)
    raw = s.read("answers", closed["raw"])
    train = s.read("train", closed["fit"])
    all_ = list(cases(pin))
    records = [evaluate(*sample) for sample in all_]
    assert len(records) * 3 == closed["n"]
    arms = {k: summary(records, k) for k in s.ARM}
    assert all(arms[k]["ns"] == raw["request_ns"][k] for k in s.ARM)
    contrasts = {
        m + "-" + n: score(all_, records, m, n)
        for m, n in (
            ("context", "writer"),
            ("context", "current"),
            ("current", "writer"),
        )
    }
    a, b = arms["context"], arms["writer"]
    native = contrasts["context-writer"]
    changes = dict(
        required=len(records) >= 48,
        calibrated=train["models"]["context"]["policy"]["qualified"],
        later=native["ci"][0] > -0.02,
        calls=10 * a["writer"] <= 9 * b["writer"],
        time=10 * a["ns"] <= 9 * b["ns"],
        solved=a["solved"] + 2 >= b["solved"],
    )
    return records, dict(
        families=len(records),
        arms=arms,
        comparisons=contrasts,
        tests=changes,
        qualifies=all(changes.values()),
        seed=s.SEED,
        draws=10000,
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.file("freeze"),
        s.ROOT / "grade.py",
        "equisymbol/amount_calculation.py",
    )
    rows, doc = report(pin)
    print(doc["tests"], flush=True)
    s.end(
        "result", t, b, freeze=pin, rows=c.rows(s.BASE / "grades.jsonl.gz", rows), **doc
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
