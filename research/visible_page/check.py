"""Second calculation from the original records, using separate arithmetic and draws."""

from collections import defaultdict, Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import re
import sys

import numpy as np

from . import study as s, seal
from .study import c


def reciprocal_check(body):
    """Reduce signs, parentheses and operators with a separate explicit stack."""
    stack = []
    values = []

    def reduce():
        operator = stack.pop()
        right = values.pop()
        if operator == "neg":
            values.append(-right)
        elif operator == "pos":
            values.append(right)
        else:
            left = values.pop()
            if operator == "+":
                values.append(left + right)
            elif operator == "-":
                values.append(left - right)
            elif operator == "*":
                values.append(left * right)
            elif operator == "/":
                values.append(left / right)
            else:
                raise ValueError("Unknown operator")

    rank = {"pos": 3, "neg": 3, "*": 2, "/": 2, "+": 1, "-": 1, "(": 0}
    start = True
    terms = []
    ops = 0
    lines = body.replace("×", "*").replace("÷", "/").replace("−", "-")
    tokens = re.findall(r"\d[\d,]*(?:\.\d+)?|\.\d+|[^\s]", lines, flags=re.ASCII)
    for tok in tokens:
        if tok == "(" and start:
            stack.append(tok)
        elif tok == ")" and not start:
            while stack and stack[-1] != "(":
                reduce()
            assert stack.pop() == "("
        elif tok in ("+", "-") and start:
            stack.append("pos" if tok == "+" else "neg")
        elif tok in rank and not start:
            assert tok != "("
            while stack and rank[stack[-1]] >= rank[tok]:
                reduce()
            stack.append(tok)
            ops += 1
            start = True
        else:
            assert start
            parts = tok.split(".")[0].split(",")
            if len(parts) > 1:
                assert 1 <= len(parts[0]) <= 3 and all(len(v) == 3 for v in parts[1:])
            values.append(Fraction(Decimal(tok.replace(",", ""))))
            terms.append(tok)
            start = False
    while stack:
        reduce()
    assert len(values) == 1 and not start
    return values[0], terms, ops


def nearest(number):
    x, y = divmod(abs(number) * 100, 1)
    return int((x + (y >= Fraction(1, 2))) * (-1 if number < 0 else 1))


def decision(q, raw, arm, index):
    unit = q["scale"] or "none"
    try:
        y = Fraction(Decimal(str(q["answer"]).strip().replace(",", "")))
        assert unit in ("none", "thousand", "million", "billion", "percent")
    except InvalidOperation:
        y = None
    r = raw["response"]
    a = raw["calculation"]
    parsed = a["status"] == "parsed"
    correct = scale = close = rounded = traced = False
    ops = located = 0
    terms = []
    if parsed:
        assert r["stop"] == "eos"
        body, u = map(str.strip, r["text"].split("|"))
        x, terms, ops = reciprocal_check(body)
        outcome = a["result"]
        assert (
            x == Fraction(outcome["rational"])
            and ops == outcome["operations"]
            and body == outcome["formula"]
        )
        assert arm != "number" or not ops
        assert terms == [t["digits"] for t in outcome["operands"]]
        for term, data in zip(terms, outcome["operands"], strict=True):
            expected = index.get(str(Fraction(term.replace(",", ""))), [])
            assert len(expected) == data["count"] and expected[:4] == data["examples"]
            located += int(bool(expected))
        traced = located == len(terms)
        scale = y is not None and u.lower() == unit
        close = y is not None and 100 * abs(x - y) <= 1
        rounded = y is not None and nearest(x) == nearest(y)
        assert nearest(x) == 100 * Fraction(outcome["rounded"])
        correct = close and scale
    return dict(
        exact=correct,
        value=close,
        unit=scale,
        rounded=rounded,
        matched_round=rounded and scale,
        parsed=parsed,
        complete=r["stop"] == "eos",
        computes=ops > 0,
        traced=traced,
        terms=len(terms),
        located=located,
        ns=raw["wall_ns"],
        tokens=len(r["ids"]),
        input_tokens=r["details"].get("input_pieces", 0),
    )


def audit(rows, result):
    by = defaultdict(list)
    for r in rows:
        by[r["source"]].append(r["readings"])
    keys = sorted(by)
    assert len(rows) == result["n"] and len(keys) == result["reports"]
    groups = np.array([len(by[k]) for k in keys])
    ratings = {}
    rates = {}
    for arm in s.ARM:
        model = result["models"][arm]
        counts = Counter()
        for x in rows:
            counts.update(x["readings"][arm])
        assert dict(counts) == model["counts"]
        scores = np.array([sum(int(x[arm]["exact"]) for x in by[k]) for k in keys])
        ratings[arm] = scores
        assert np.isclose(np.average(scores / groups), model["source_equal"])
        assert (scores == groups).sum() == model["source_complete"]
        rates[arm] = counts["exact"] / len(rows)
    draws = np.random.default_rng(20270104).choice(len(keys), size=(10000, len(keys)))
    multiples = np.stack([np.bincount(row, minlength=len(keys)) for row in draws])
    denom = multiples @ groups
    assert len(result["comparisons"]) == 5
    lower = {}
    for name, d in result["comparisons"].items():
        left, right = name.split("_")
        lefts = multiples @ ratings[left]
        rights = multiples @ ratings[right]
        ci = np.percentile((lefts - rights) / denom, [2.5, 97.5])
        lower[name] = min(ci)
        changes = Counter(
            int(x["readings"][left]["exact"]) - int(x["readings"][right]["exact"])
            for x in rows
        )
        assert (changes[1], changes[-1]) == (d["gain"], d["loss"])
        assert abs(d["difference"] - (changes[1] - changes[-1]) / len(rows)) < 1.0e-12
        assert np.max(np.abs(ci - d["ci"])) < 1.0e-12
    minimum = len(keys) >= 12 and len(rows) >= 96
    both = (
        minimum
        and rates["both"] >= 0.6
        and all(lower["both_" + k] > 0 for k in ("number", "expression", "exchanged"))
    )
    formula = minimum and rates["expression"] >= 0.6 and lower["expression_number"] > 0
    assert result["eligible"] == dict(both=both, expression=formula)


def main(pin):
    t, b = s.begin(
        "verification",
        s.ROOT / "check.py",
        s.file("result"),
        s.file("freeze"),
        s.file("answers"),
        s.file("panel"),
        s.ROOT / "seal.py",
        s.DEV,
    )
    result = s.read("result", pin)
    frozen = s.read("freeze", result["freeze"])
    release, selection, cases, records = seal.collection(frozen["answers"])
    reference = {
        (r["doc"]["uid"], v["uid"]): v
        for r in c.read(s.DEV, s.ART[s.DEV])
        for v in r["questions"]
    }
    rows = list(c.consume(s.MICRO, result["rows"]))
    assert selection["counts"]["strict_sources"] == 1 and not result["strict"]
    for case, record, row in zip(cases, records, rows, strict=True):
        q = reference[case["document"], case["question"]]
        assert row["ordinal"] == case["ordinal"] and case["source"] == row["source"]
        assert q["question"] == case["text"] and q["answer_type"] == "arithmetic"
        assert row["readings"] == {
            k: decision(q, r, k, record["view"]["numbers"])
            for k, r in record["arms"].items()
        }
    audit(rows, result)
    s.end(
        "verification",
        t,
        b,
        result=pin,
        eligible=result["eligible"],
        reports=result["reports"],
        pages=len(rows),
        intervals=len(result["comparisons"]),
        replies=release["calls"],
        strict=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
