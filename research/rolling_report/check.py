"""Recount the held turns and all transitions from the sealed outputs.

The reference join uses ranked source hashes. Decimal comparisons and program
replay here deliberately do not use the rational calculation module.
"""

from collections import Counter
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
import re
import sys
import numpy as np
from . import data, study as s
from .study import c


def numeric(x):
    if not isinstance(x, str) or len(x) > 96:
        return None
    x = x.strip().replace("−", "-")
    if x.startswith("(") and x.endswith(")"):
        v = x[1:-1].strip()
        if v.startswith(("-", "+", "$+", "$-")):
            return None
        x = "-" + v
    x = x.removesuffix(".").strip()
    if "%" in x and "$" in x:
        return None
    factor = Decimal(".01") if x.endswith("%") else Decimal(1)
    x = x.removesuffix("%").strip()
    if x.startswith(("$+", "$-")):
        x = x[1] + x[0] + x[2:]
    neg = x.startswith("-")
    if x.startswith(("-", "+")):
        x = x[1:].strip()
    x = x.removeprefix("$").strip()
    p = re.fullmatch(r"([0-9,]*)(\.[0-9]+)?([eE][+-]?[0-9]{1,2})?", x)
    if not p or (not p[1] and not p[2]):
        return None
    if "," in x:
        groups = p[1].split(",")
        if not 0 < len(groups[0]) <= 3 or any(len(g) != 3 for g in groups[1:]):
            return None
    x = Decimal(x.replace(",", "")) * factor
    if x > 10**20:
        return None
    return -x if neg else x


def match(text, goal):
    if text is None:
        return False
    if goal in ("yes", "no"):
        return text.strip().casefold().removesuffix(".") == goal
    value = numeric(text)
    return value is not None and abs(value - Decimal(str(goal))) <= Decimal(".00001")


def arithmetic(op, p, q):
    a, b = numeric(p), numeric(q)
    if a is None or b is None:
        return None
    if op == "add":
        z = a + b
    elif op == "subtract":
        z = a - b
    elif op == "multiply":
        z = a * b
    elif not b:
        return None
    elif op == "divide":
        z = a / b
    else:
        assert op == "change"
        z = (a - b) / b
    if abs(z) > 10**20:
        return None
    z = z.quantize(Decimal(".00001"), rounding=ROUND_HALF_EVEN)
    return format(z, "f").rstrip("0").rstrip(".") if z else "0"


def verify(record):
    freeze = s.read("freeze", record["freeze"])
    raw = s.read("answers", freeze["raw"])
    panel = s.read("panel", freeze["panel"])
    ledger = list(c.consume(s.BASE / "grades.jsonl.gz", record["rows"]))
    runs = list(c.consume(s.ledger("replies"), raw["answers"]))
    val, digest = data.entries("dev")
    assert panel["dev"] == digest
    ref = {c.digest(x["id"]): x["annotation"]["exe_ans_list"] for x in val}
    source = panel["cases"]
    family = len(source)
    assert family == record["families"] and len(ledger) == family
    assert len(runs) == family * 3
    arms = record["arms"]
    seq = {}
    codes = {}
    per = {}
    results = {}
    tested = 0
    for mode in ("current", "context", "writer"):
        times = []
        energies = []
        later = []
        passed = []
        summed = Counter()
        op = Counter()
        stops = Counter()
        branches = Counter()
        output = []
        texts = []
        labels = []
        for i, (case, summary) in enumerate(zip(source, ledger, strict=True)):
            targets = ref[case["id"]]
            report = summary["arms"][mode]
            (run,) = [v for v in runs[3 * i : 3 * i + 3] if v["arm"] == mode]
            assert (
                summary["index"] == run["index"] == i
                and run["source"] == case["page"] == summary["source"]
            )
            assert report["joules"] == run["joules"]
            energies.append(run["joules"])
            correct = []
            thread = []
            method = []
            for j, (v, h, target) in enumerate(
                zip(run["turns"], report["turns"], targets, strict=True)
            ):
                tested += 1
                r = v["reply"]
                text = r["text"]
                stop = r["stop"]
                assert h["ns"] == v["ns"] and stop == h["stop"]
                times.append(v["ns"])
                stops[stop] += 1
                ok = stop in {"eos", "complete"} and match(text, target)
                correct.append(ok)
                assert ok == h["correct"]
                plan = v["plan"]
                decisions = plan["decision"] if plan else "always"
                assert h["branch"] == decisions
                branches[decisions] += 1
                method.append(r["engine"] == "calculation")
                if method[-1]:
                    p = plan["program"]
                    g = h["program"]
                    assert (
                        g["operation"] == p["operation"]
                        and stop == "complete"
                        and p["turns"] == g["positions"]
                    )
                    a, b = (i - 1 for i in p["turns"])
                    assert (
                        a != b
                        and j - 4 <= min(a, b)
                        and 0 <= min(a, b) <= max(a, b) < j
                    )
                    assert (
                        thread[a][1]
                        and thread[b][1]
                        and p["operands"] == [thread[a][0], thread[b][0]]
                    )
                    assert (
                        text
                        == p["result"]
                        == arithmetic(p["operation"], *p["operands"])
                    )
                    potential = match(
                        arithmetic(p["operation"], str(targets[a]), str(targets[b])),
                        target,
                    )
                    used = correct[a] and correct[b]
                    assert (
                        used == g["used_correct"]
                        and potential == g["correct_from_original"]
                    )
                    op[f"{int(used)}{int(potential)}{int(ok)}"] += 1
                    summed["programs"] += 1
                    summed["paid_correct"] += ok
                else:
                    assert h["program"] is None and r["engine"] == "general"
                    summed["writer"] += 1
                thread.append((text, stop in {"eos", "complete"}))
            later.append(sum(correct[1:]) / len(correct[1:]))
            passed.append(all(correct))
            summed["first"] += correct[0]
            summed["after_one"] += sum(correct[1:])
            summed["correct"] += sum(correct)
            output.append(correct)
            texts.append(thread)
            labels.append(method)
        results[mode] = output
        seq[mode] = texts
        codes[mode] = labels
        per[mode] = np.array(later)
        gold = arms[mode]
        for k in (
            "programs",
            "writer",
            "paid_correct",
            "first",
            "after_one",
            "correct",
        ):
            assert summed[k] == gold[k]
        assert (
            sum(times) == gold["ns"]
            and len(times) == gold["n"]
            and len(times) - family == gold["later"]
        )
        assert sum(energies) == gold["board_joules"] and sum(passed) == gold["solved"]
        assert abs(np.mean(later) - gold["family"]) < 1e-14
        assert (
            dict(op) == gold["by_operands"]
            and dict(stops) == gold["stops"]
            and dict(branches) == gold["decisions"]
        )
    maxdiff = 0.0
    for name, t in record["comparisons"].items():
        x, y = name.split("-")
        transitions = Counter()
        for i in range(family):
            for j, out in enumerate(results[x][i]):
                group = (
                    "downstream"
                    if seq[x][i][:j] != seq[y][i][:j]
                    else (
                        "at_substitution"
                        if codes[x][i][j] or codes[y][i][j]
                        else "same_writer"
                    )
                )
                transitions[
                    group
                    + "_"
                    + ["minus", "tie", "plus"][1 + int(out) - int(results[y][i][j])]
                ] += 1
                if seq[x][i][j] != seq[y][i][j]:
                    transitions[group + "_change"] += 1
        assert dict(transitions) == t["events"]
        rng = np.random.default_rng(20270102)
        ix = rng.choice(family, (10000, family))
        values = (per[x][ix] - per[y][ix]).sum(axis=1) / family
        interval = np.percentile(values, [2.5, 97.5])
        maxdiff = max(
            maxdiff,
            abs(float(np.mean(per[x]) - np.mean(per[y])) - t["estimate"]),
            float(np.max(np.abs(interval - t["ci"]))),
        )
    assert maxdiff < 1e-13 and family < 48 and not record["qualifies"]
    return dict(
        n=tested,
        programs=sum(x["programs"] for x in arms.values()),
        pairs=len(record["comparisons"]),
        max_delta=maxdiff,
        unique_families=family,
        verified=True,
    )


def main(pin):
    t, b = s.begin(
        "verification",
        s.file("result"),
        s.ROOT / "check.py",
        s.BASE / "grades.jsonl.gz",
    )
    result = s.read("result", pin)
    with localcontext() as ctx:
        ctx.prec = 512
        summary = verify(result)
    s.end("verification", t, b, result=pin, **summary)


if __name__ == "__main__":
    main(*sys.argv[1:])
