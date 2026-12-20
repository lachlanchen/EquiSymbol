"""Compare physical prefixes through their first divergence on the same question."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

from research.visual_dialogue import common as c
from . import capture, choose as d, grade

CHECK = d.E / "transfer.json"
THEORY = Path("research/formal/PageAlphabet.lean")


def same_unit(a, b):
    values = [float(v).as_integer_ratio() for v in (*a, *b)]
    unit = max(q for _, q in values)
    common = [u * (unit // q) for u, q in values]
    return common[: len(a)], common[len(a) :], unit


def steps(case):
    names = [None] + list(case["input"]["slots"])
    data = case["answer"]
    if len(set(names)) != len(names) or len(names) < 2:
        raise ValueError("Expected distinct marks")
    drawn = []
    out = []
    for action, scores in zip(data["actions"], data["logits"], strict=True):
        if len(scores) != len(names) or action != scores.index(max(scores)):
            raise ValueError("Changed decision")
        if action:
            drawn.append(names[action])
        out.append((names[action], dict(zip(names, scores, strict=True))))
    if (
        not out
        or drawn != data["marks"]
        or any(m is None for m, _ in out[:-1])
        or (out[-1][0] is None) != (data["stop"] == "stop")
    ):
        raise ValueError("Changed feedback or stop")
    return out


def compare(first, second):
    a, b = steps(first), steps(second)
    decisions = []
    for (x, s), (y, t) in zip(a, b):
        if s.keys() != t.keys():
            raise ValueError("Non-bijective alphabet")
        # Align by physical digest. The integer unit is the least common
        # denominator of the serialized scores, including the stop.
        u, v, unit = same_unit(list(s.values()), [t[k] for k in s])
        delta = [r - left for left, r in zip(u, v, strict=True)]
        w = max(delta) - min(delta)

        def gap(z):
            high, second = sorted(z, reverse=True)[:2]
            return high - second

        g, h = gap(u), gap(v)
        if (g > w or h > w) and x != y:
            raise ArithmeticError("Counterexample to margin transfer")
        decisions.append(
            dict(g=g, h=h, w=w, unit=unit, same=x == y, stop=x is None or y is None)
        )
        if x != y:
            break
    p, q = first["answer"], second["answer"]
    same = (p["marks"], p["stop"]) == (q["marks"], q["stop"])
    if same != all(d["same"] for d in decisions) or same and len(a) != len(b):
        raise ValueError("Lost first difference")
    return dict(
        steps=decisions,
        same=same,
        numbers=p["actions"] == q["actions"],
        nonempty=bool(p["marks"]),
        terminated=p["stop"] == q["stop"] == "stop",
        certificate=all(z["g"] > z["w"] for z in decisions),
        reverse_certificate=all(z["h"] > z["w"] for z in decisions),
    )


def check(turn, grade_row, other):
    views = turn["views"]
    a, b = views["clear"], views[other]
    original = a["input"]["slots"]
    expected = original[1:] + original[:1] if other == "rotate" else original
    if expected != b["input"]["slots"]:
        raise ValueError("Wrong address change")
    t = compare(a, b)
    for name, item in (("clear", a), (other, b)):
        answer = item["answer"]
        summary = grade_row["views"][name]
        if (
            summary["sequence"]
            != c.digest(c.orjson.dumps([answer["marks"], answer["stop"]]))
            or summary["emitted"] != len(answer["marks"])
            or summary["stop"] != answer["stop"]
        ):
            raise ValueError("Unexpected grade address")
    p, q = [grade_row["views"][name]["success"] for name in ("clear", other)]
    assert not t["same"] or p == q
    assert not (p and q) or t["same"]
    if other == "rotate":
        assert len(original) >= 2
        assert not t["nonempty"] or not (t["numbers"] and t["same"])
    else:
        assert t["same"] == t["numbers"]
    return dict(first=p, second=q, **t)


def tally(items):
    s = [step for r in items for step in r["steps"]]

    def count(f):
        return sum(int(bool(f(r))) for r in items)

    return dict(
        n=len(items),
        terminated=count(lambda r: r["terminated"]),
        same_numbers=count(lambda r: r["numbers"]),
        same_ink_stop=count(lambda r: r["same"]),
        same_nonempty=count(lambda r: r["same"] and r["nonempty"]),
        new_ink_fixed_digits=count(
            lambda r: r["numbers"] and r["nonempty"] and not r["same"]
        ),
        different_digits_same_ink=count(lambda r: r["same"] and not r["numbers"]),
        both_right=count(lambda r: r["first"] and r["second"]),
        stable_wrong=count(lambda r: r["same"] and not r["first"]),
        gain=count(lambda r: r["second"] and not r["first"]),
        loss=count(lambda r: r["first"] and not r["second"]),
        certified=count(lambda r: r["certificate"]),
        reverse_certified=count(lambda r: r["reverse_certificate"]),
        certified_correct=count(lambda r: r["certificate"] and r["first"]),
        certified_wrong=count(lambda r: r["certificate"] and not r["first"]),
        decisions=len(s),
        stop_tests=sum(q["stop"] for q in s),
        certified_steps=sum(q["g"] > q["w"] for q in s),
        tied_steps=sum(not q["g"] or not q["h"] for q in s),
        first_different=Counter(str(len(r["steps"])) for r in items if not r["same"]),
    )


def main(freeze, score, protocol):
    if not __debug__:
        raise RuntimeError("Use an assertion-enabled interpreter")
    if CHECK.exists():
        raise FileExistsError(CHECK)
    clock = c.start()
    c.check(d.E / "alphabet.md", protocol)
    axioms = c.read(d.E / "axioms.json")
    assert axioms["count"] == 14 and axioms["modules"][str(THEORY)]["source"] == c.sha(
        THEORY
    )
    brief = c.read(grade.SCORE, score)
    assert brief["freeze"] == freeze
    c.verify(brief["bindings"])
    lock = c.read(capture.SEAL, freeze)
    binds, spec, roster, runs = capture.open_both(lock["fit"], lock["releases"])
    assert (
        lock["bindings"] == binds
        and lock["requests"] == spec["requests"]
        and lock["groups"] == len(roster)
    )
    scores = list(c.consume(d.W / "scores.jsonl.gz", brief["rows"]))
    keyed = {(r["arm"], r["rank"]): r for r in scores}
    assert len(keyed) == len(scores) == len(roster) * 2
    audit = []
    out = {}
    for arm, rows in runs.items():
        out[arm] = {}
        for other in ("rotate", "blind"):
            sets = {"sign": [], "word": []}
            for page in rows:
                rank = page["source"]["rank"]
                grades = keyed[arm, rank]
                pool = grades["pool"]
                assert (
                    pool == page["source"]["pool"]
                    and grades["family"] == page["source"]["family"]
                )
                for i, (t, g) in enumerate(
                    zip(page["turns"], grades["turns"], strict=True)
                ):
                    item = check(t, g, other)
                    sets[pool].append(item)
                    stored = {
                        **item,
                        "steps": [
                            {
                                k: str(v) if k in ("w", "g", "h", "unit") else v
                                for k, v in step.items()
                            }
                            for step in item["steps"]
                        ],
                    }
                    audit.append(
                        dict(arm=arm, condition=other, rank=rank, i=i, **stored)
                    )
            out[arm][other] = {k: tally(rows) for k, rows in sets.items()}
    assert len(audit) == 3584
    log = c.rows(d.W / "transfer.jsonl.gz", audit)
    rec = dict(
        bindings={
            **c.pins([d.R / "transfer.py", THEORY, d.E / "axioms.json"]),
            str(grade.SCORE): score,
            str(capture.SEAL): freeze,
            str(d.E / "alphabet.md"): protocol,
        },
        counts=out,
        records=log,
        cost=c.cost(clock),
    )
    print("transfer", c.save(CHECK, rec), out["adapted"]["rotate"])


if __name__ == "__main__":
    main(*sys.argv[1:])
