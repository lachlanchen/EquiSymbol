"""Open the numeric references only after all application records are closed."""

from collections import Counter
from fractions import Fraction
from statistics import median
import sys
import numpy as np
from . import study as s, seal
from .study import c
from equisymbol import visible_math as calc

PAIRS = (
    ("both", "number"),
    ("both", "expression"),
    ("both", "exchanged"),
    ("expression", "number"),
    ("both", "glyphs"),
)


def reference(question):
    try:
        gold = Fraction(str(question["answer"]).strip().replace(",", ""))
    except (ValueError, ZeroDivisionError, KeyError):
        return None, None
    unit = question.get("scale", "") or "none"
    return (gold, unit) if unit in calc.UNITS else (None, None)


def score(q, response):
    proposal = response["calculation"]
    gold, unit = reference(q)
    reply = response["response"]
    output = proposal.get("result")
    value = None if output is None else Fraction(output["rational"])
    given = value is not None and gold is not None
    close = given and abs(value - gold) <= Fraction(1, 100)
    scale = given and output["unit"] == unit
    return dict(
        exact=bool(close and scale),
        value=bool(close),
        unit=bool(scale),
        rounded=bool(given and calc.show(value) == calc.show(gold)),
        matched_round=bool(scale and calc.show(value) == calc.show(gold)),
        parsed=output is not None,
        complete=reply["stop"] == "eos",
        computes=bool(output and output["operations"] > 0),
        traced=bool(output and output["traced"]),
        terms=len(output["operands"]) if output else 0,
        located=sum(term["count"] > 0 for term in output["operands"]) if output else 0,
        ns=response["wall_ns"],
        tokens=len(reply["ids"]),
        input_tokens=reply["details"].get("input_pieces", 0),
    )


def rows(cases, observations):
    ref = {}
    for case in c.read(s.DEV, s.ART[s.DEV]):
        doc = case["doc"]
        for q in case["questions"]:
            address = doc["uid"], q["uid"]
            assert address not in ref
            ref[address] = (doc, q)
    for item, reading in zip(cases, observations, strict=True):
        doc, q = ref[item["document"], item["question"]]
        assert (
            c.digest(doc["source"].encode()) == item["source"]
            and c.digest(q["question"].encode()) == item["prompt"]
        )
        assert q["answer_type"] == "arithmetic"
        gold, unit = reference(q)
        yield dict(
            ordinal=item["ordinal"],
            source=item["source"],
            scale=unit,
            valid=gold is not None,
            readings={k: score(q, reading["arms"][k]) for k in s.ARM},
        )


def summary(items, k, groups):
    answers = [r["readings"][k] for r in items]
    count = Counter()
    for ans in answers:
        for name, value in ans.items():
            count[name] += int(value)
    table = Counter(
        r["source"] for r, x in zip(items, answers, strict=True) if x["exact"]
    )
    return dict(
        counts=count,
        source_equal=float(np.mean([table[g] / size for g, size in groups.items()])),
        source_complete=sum(table[g] == size for g, size in groups.items()),
        median_s=median(x["ns"] for x in answers) / 1e9,
        p95_s=float(np.quantile([x["ns"] for x in answers], 0.95)) / 1e9,
        traced_correct=sum(x["exact"] and x["traced"] for x in answers),
        calculation_correct=sum(x["computes"] and x["exact"] for x in answers),
        with_term=sum(x["located"] > 0 for x in answers),
    )


def compare(items):
    groups = Counter(row["source"] for row in items)
    owner = sorted(groups)
    positions = [owner.index(row["source"]) for row in items]
    y = {k: np.array([int(x["readings"][k]["exact"]) for x in items]) for k in s.ARM}
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    ids = rng.integers(len(owner), size=(s.REPS, len(owner)))
    sizes = np.array([groups[g] for g in owner])
    denom = sizes[ids].sum(1)
    differences = {}
    for new, old in PAIRS:
        d = y[new] - y[old]
        totals = np.bincount(positions, weights=d, minlength=len(owner))
        draws = totals[ids].sum(1) / denom
        differences[new + "_" + old] = dict(
            difference=float(d.mean()),
            gain=int((d == 1).sum()),
            loss=int((d == -1).sum()),
            equal_report=float((totals / sizes).mean()),
            ci=np.quantile(draws, [0.025, 0.975]).tolist(),
        )
    per = {k: summary(items, k, groups) for k in s.ARM}
    per_unit = {}
    for u in sorted(set(r["scale"] or "missing" for r in items)):
        sub = [r for r in items if (r["scale"] or "missing") == u]
        per_unit[u] = dict(
            n=len(sub),
            correct={k: sum(x["readings"][k]["exact"] for x in sub) for k in s.ARM},
        )
    permission = len(groups) >= 12 and len(items) >= 96
    limits = {k: v["ci"][0] for k, v in differences.items()}
    return dict(
        n=len(items),
        reports=len(groups),
        missing=sum(not row["valid"] for row in items),
        by_scale=per_unit,
        models=per,
        comparisons=differences,
        power=permission,
        eligible=dict(
            both=bool(
                permission
                and y["both"].mean() >= 0.60
                and min(
                    limits["both_" + k] for k in ("number", "expression", "exchanged")
                )
                > 0
            ),
            expression=bool(
                permission
                and y["expression"].mean() >= 0.60
                and limits["expression_number"] > 0
            ),
        ),
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.file("freeze"),
        s.file("answers"),
        s.file("panel"),
        s.ROOT / "grade.py",
        s.ROOT / "seal.py",
        s.CALC,
        s.DEV,
    )
    frozen = s.read("freeze", pin)
    release, source, cases, observed = seal.collection(frozen["answers"])
    assert frozen["data"] == dict(
        streams=release["streams"],
        replies=release["replies"],
        samples=source["samples"],
    )
    rec = list(rows(cases, observed))
    result = compare(rec)
    s.end(
        "result",
        t,
        b,
        freeze=pin,
        strict=False,
        panel=release["panel"],
        answers=frozen["answers"],
        rows=c.rows(s.MICRO, rec),
        **result,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
