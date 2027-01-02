"""Recount the closed experiment with a separate stack parser and histogram bootstrap."""

from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
import re
import sys
from unicodedata import normalize
import numpy as np

from . import study as s, grade as g
from .study import c


def literal(raw):
    val = raw.strip(" ")
    if not val or not val.isascii():
        raise ValueError()
    sign = val[0] in "+-"
    number = val[sign:]
    integer, sep, frac = number.partition(".")
    if sep and not frac.isdigit():
        raise ValueError()
    if not integer and not frac:
        raise ValueError()
    parts = integer.split(",")
    if integer and not all(group.isdigit() for group in parts):
        raise ValueError()
    if len(parts) > 1 and (
        len(parts[0]) > 3 or any(len(group) != 3 for group in parts[1:])
    ):
        raise ValueError()
    return Fraction(Decimal(val.replace(",", "")))


def numerals(text):
    expr = r"(?:(?<![0-9])[-+])?(?:[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
    return [literal(tok) for tok in re.findall(expr, normalize("NFKC", text))]


def evaluate(text):
    """A separate operator stack. Reject adjacent operands and implicit products."""
    priority = {"+": 1, "-": 1, "*": 2, "/": 2, "neg": 3, "pos": 3}
    values = []
    symbols = []
    need_number = True

    def reduce_top():
        if not symbols or not values:
            raise ValueError()
        op = symbols.pop()
        b = values.pop()
        if op in ("neg", "pos"):
            values.append(None if b is None else -b if op == "neg" else b)
        else:
            if not values or op not in priority:
                raise ValueError()
            a = values.pop()
            if b is None or a is None or (op == "/" and b == 0):
                values.append(None)
            elif op == "*":
                values.append(a * b)
            elif op == "/":
                values.append(a / b)
            elif op == "-":
                values.append(a - b)
            else:
                values.append(a + b)

    for token in re.findall("[0-9.,]+|[^0-9., ]", text):
        if need_number:
            if token in ("+", "-", "("):
                symbols.append({"-": "neg", "+": "pos", "(": "("}[token])
            else:
                values.append(literal(token))
                need_number = False
        elif token == ")":
            while symbols and symbols[-1] != "(":
                reduce_top()
            if not symbols:
                raise ValueError()
            symbols.pop()
        elif token in ("+", "-", "*", "/"):
            while (
                symbols
                and symbols[-1] != "("
                and priority[symbols[-1]] >= priority[token]
            ):
                reduce_top()
            symbols.append(token)
            need_number = True
        else:
            raise ValueError()
    if need_number:
        raise ValueError()
    while symbols:
        reduce_top()
    if len(values) != 1:
        raise ValueError()
    return values[0]


def parse(text, kind):
    if kind == "number":
        return literal(text), 0, 0, False
    lhs, sep, number = text.partition("|")
    if not sep:
        raise ValueError()
    expect = literal(number)
    eqs = lhs.split(";")
    true = 0
    for e in eqs:
        arg, sign, out = e.partition("=")
        if not sign:
            raise ValueError()
        right = literal(out)
        true += int(evaluate(arg) == right)
    return expect, len(eqs), true, right == expect


def audit(call, mode, target):
    ans = call["answers"].get(mode)
    txt = "" if ans is None else ans["text"]
    end = bool(ans and ans["stop"] == "eos")
    vals = numerals(txt)
    last = int(bool(vals) and vals[-1] == target)
    try:
        r, all_n, true_n, agrees = parse(txt, mode)
    except ValueError:
        r, all_n, true_n, agrees = None, 0, 0, False
    consistent = int(all_n == true_n and agrees)
    correct = int(end and r == target)
    return dict(
        requests=1,
        answered=int(end and txt != ""),
        empty=int(end and txt == ""),
        capped=int(ans is not None and not end),
        absent=int(ans is None),
        valid=int(r is not None),
        malformed=int(bool(txt) and r is None),
        last=last,
        last_end=last * end,
        equations=all_n,
        true_equations=true_n,
        consistent=consistent,
        exact=correct,
        joint=correct * consistent,
    )


def assignments(doc):
    reader = s.read("reopen", doc["reopen"])
    received = s.read("emit", reader["emit"])
    seen = s.read("observe", reader["observe"])
    data = s.read("panel", reader["panel"])
    for manifest in (received, seen, data):
        for path in manifest["files"]:
            s.file(manifest, path)
    questions = {q["key"]: q for q in s.rows(data, "questions.gz")}
    source = {q["key"]: q for q in s.rows(seen, "views.gz")}
    targets = {q["key"]: literal(q["answer"]) for q in s.rows(data, "labels.gz")}
    assert questions.keys() == source.keys() == targets.keys() and len(questions) == 900
    matrix = {
        (z["model"], z["view"], z["key"]): z for z in s.rows(received, "answers.gz")
    }
    assert len(matrix) == 3600
    tables = defaultdict(dict)
    stats = defaultdict(Counter)
    labels = defaultdict(dict)
    counts = Counter()
    for row in s.rows(doc, "grades.gz"):
        key = row["key"]
        q = questions[key]
        view = row["view"]
        arm = row["arm"]
        stage, mode = arm.split("_")
        item = matrix[stage, view, key]
        expected = targets[key]
        details = audit(item, mode, expected)
        assert details == row["trial"] and str(expected) == row["target"]
        assert row["answer"] == (
            item["answers"][mode]["output"] if mode in item["answers"] else None
        )
        assert all(
            row[k] == q[k]
            for k in ("language", "corpus", "group", "instance", "fallback")
        )
        address = (q["group"], q["instance"])
        samples = (q["corpus"], arm, view)
        assert address not in tables[samples]
        labels[q["corpus"]][address] = expected
        tables[samples][address] = details["exact"]
        stats[samples].update(details)
        raw = numerals(q["text"])
        v = source[key]["typed_print" if view == "typed" else "observed"]
        rep = None if v is None else numerals(v)
        check = dict(
            quantities=len(raw),
            visible=int(bool(raw)),
            same=int(raw == rep),
            unseen=int(expected not in raw),
        )
        assert check == row["source"]
        loc = stats[samples, "source"]
        loc.update(check)
        loc["correct_unseen"] += details["exact"] * check["unseen"]
        tag = (
            "no_digits"
            if not raw
            else "digits_intact"
            if raw == rep
            else "digits_changed"
        )
        loc[tag] += 1
        loc[tag + "_correct"] += details["exact"]
        if q["fallback"]:
            loc["fallback_problems"] += 1
            loc["fallback_correct"] += details["exact"]
        counts.update(
            trials=1,
            answered=details["answered"],
            identities=details["equations"],
            true=details["true_equations"],
        )
    assert counts["trials"] == doc["rows"] == 7200
    for k in tables:
        collection, arm, view = k
        ref = doc["report"][collection]["arms"][arm]["views"][view]
        assert stats[k] == Counter(ref["counts"]) and stats[k, "source"] == Counter(
            ref["source"]
        )
    return tables, labels, counts, reader["complete"]


def resample(groups, values, refs):
    n = len(groups)
    rng = np.random.Generator(np.random.PCG64(30270511))
    hist = np.stack(
        [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(10000)]
    )
    errors = []
    findings = {}
    for k, v in values.items():
        ref = refs[k]
        samples = np.sort((hist @ v) / n)
        lo = (samples[249] + 39 * samples[250]) / 40
        hi = (39 * samples[9749] + samples[9750]) / 40
        estimate = sum(v.tolist()) / n
        errors.extend(
            [abs(ref["point"] - estimate), abs(ref["low"] - lo), abs(ref["high"] - hi)]
        )
        assert (ref["more"], ref["less"], ref["tied"]) == (
            sum(v > 0),
            sum(v < 0),
            sum(v == 0),
        )
        findings[k] = (estimate, float(lo), float(hi))
    assert max(errors) < 1e-12
    return findings, float(max(errors))


def repeat(doc, data, labels, reopened):
    limits = {}
    drift = 0.0
    count = 0
    total = None
    for code, n, m in (("symbolic", 100, 4), ("en", 250, 1), ("zh", 250, 1)):
        reference = doc["report"][code]
        assert (reference["families"], reference["variants"]) == (n, m)
        variations = [len({labels[code][j, t] for t in range(m)}) > 1 for j in range(n)]
        assert sum(variations) == reference["varied"]
        measures = {}
        refs = {}
        effect = {}
        for arm in ("trained_work", "trained_number", "frozen_number", "frozen_work"):
            grids = {}
            details = reference["arms"][arm]
            for view in ("picture", "typed"):
                block = data[code, arm, view]
                assert len(block) == n * m
                grids[view] = np.array(
                    [[block[i, j] for j in range(m)] for i in range(n)]
                )
            grids["both"] = np.minimum(grids["picture"], grids["typed"])
            if code == "symbolic" and arm == "trained_work":
                total = int(grids["picture"].sum())
            for k, grid in grids.items():
                passed = grid.sum(axis=1) == m
                assert details["families"][k] == dict(
                    count=grid.sum(),
                    complete=passed.sum(),
                    varied=passed[variations].sum(),
                )
                measures[arm, k] = grid.sum(axis=1) / m
                measures[arm, "entire_" + k] = passed.astype(float)
            effect[arm] = measures[arm, "typed"] - measures[arm, "picture"]
            refs[arm] = details["typed_minus_pictured"]
        for x in (
            "trained_work_vs_trained_number",
            "trained_work_vs_frozen_work",
            "trained_number_vs_frozen_number",
            "trained_work_vs_frozen_number",
            "frozen_work_vs_frozen_number",
        ):
            a, b = x.split("_vs_")
            for v in (
                "both",
                "picture",
                "typed",
                "entire_both",
                "entire_typed",
                "entire_picture",
            ):
                effect[x, v] = measures[a, v] - measures[b, v]
                refs[x, v] = reference["pairs"][x][v]
        values, error = resample(range(n), effect, refs)
        count += len(values)
        drift = max(drift, error)
        for control in ("frozen_work", "trained_number"):
            limits[code, control] = values["trained_work_vs_" + control, "picture"]
    test = dict(
        learning=limits["symbolic", "frozen_work"][1] > 0,
        intermediate_writing=limits["symbolic", "trained_number"][1] > 0,
        minimum=total >= 240,
        transfer=min(limits[k, "trained_number"][0] for k in ("en", "zh")) >= -0.05,
        replay=reopened,
    )
    test["application"] = all(test.values())
    assert count == 102 and doc["decision"] == test
    return count, drift


def main(pin):
    t, b = s.begin("check", *g.CODE, s.R / "check.py", c.check(s.path("result"), pin))
    doc = s.read("result", pin)
    data, groups, totals, ink = assignments(doc)
    n, error = repeat(doc, data, groups, ink)
    s.finish(
        "check",
        t,
        b,
        result=pin,
        totals=totals,
        decision=doc["decision"],
        estimates=n,
        drift=error,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
