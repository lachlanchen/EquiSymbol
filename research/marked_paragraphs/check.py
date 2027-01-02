"""Recount raw drawing choices by coordinate and target image, including clustered draws."""

import sys
from collections import defaultdict
import numpy as np
from research.ink_in_context import compose, study as old
from . import study as s, freeze, grade
from .study import c


def points(sequence):
    full = sequence == [0, 1, 0, 1]
    rev = sequence == [1, 0, 1, 0]
    n = sum(v == i for i, v in zip((0, 1, 0, 1), sequence, strict=True))
    opp = sum(v == i for i, v in zip((1, 0, 1, 0), sequence, strict=True))
    return np.array([int(full), n / 4, int(rev), opp / 4], float)


def single(answer, reference):
    if not answer.get("reply"):
        assert answer["stop"] == "abstain"
        return None
    entries = {(r["key"], *r["rect"]): j for j, r in enumerate(reference)}
    assert len(entries) == len(reference)
    where = answer["box"]
    return entries.get((where["key"], *where["rect"]), -1)


def check(data, group):
    tags = (*grade.MODELS, "reversed")
    arrays = {k: np.asarray([points(t[1][k])[:2] for t in data]) for k in grade.MODELS}
    arrays["reversed"] = np.asarray([points(t[1]["pair"])[2:] for t in data])
    members = defaultdict(list)
    for j, (key, _) in enumerate(data):
        members[key].append(j)
    n = len(members)
    assert n == group["articles"] and len(data) == group["n"]
    bins = list(members.values())
    weights = np.asarray(list(map(len, bins)))
    draws = np.random.Generator(np.random.PCG64(s.SEED)).integers(0, n, size=(10000, n))
    # Count multiplicities, then perform one matrix product for all statistics.
    multiples = np.asarray([np.bincount(x, minlength=n) for x in draws], float)
    sizes = (multiples @ weights)[:, None]
    curves = {
        k: multiples @ np.stack([u[member].sum(0) for member in bins]) / sizes
        for k, u in arrays.items()
    }
    errors = []

    def compare(rows, x, centers):
        for j, name in enumerate(("whole", "request")):
            v = rows[name]
            q = np.sort(x[:, j])
            endpoints = (
                q[249] * 0.025 + q[250] * 0.975,
                q[9749] * 0.975 + q[9750] * 0.025,
            )
            errors.extend(
                [
                    abs(v["estimate"] - centers[j]),
                    abs(v["lo"] - endpoints[0]),
                    abs(v["hi"] - endpoints[1]),
                ]
            )

    for k in tags:
        values = arrays[k]
        if k != "reversed":
            row = group["scores"][k]
            assert (row["all"], row["exact"]) == (
                values[:, 0].sum(),
                4 * values[:, 1].sum(),
            )
            compare(row, curves[k], values.mean(0))
        if k != "pair":
            diff = arrays["pair"] - values
            row = group["against"]["reverse" if k == "reversed" else k]
            assert row["gain"] == sum(diff[:, 0] > 0) and row["loss"] == sum(
                diff[:, 0] < 0
            )
            compare(row, curves["pair"] - curves[k], diff.mean(0))
    assert max(errors) < 1e-12 and len(errors) == 72
    return dict(intervals=len(errors) // 3, maximum=max(errors), clusters=n)


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "check.py",
        s.R / "grade.py",
        s.R / "freeze.py",
        c.check(s.path("result"), pin),
    )
    doc = s.read("result", pin)
    closure = s.read("reopen", doc["reopen"])
    assert closure["freeze"] == doc["freeze"] and doc["previous"] == s.PRIOR
    written = s.read("freeze", doc["freeze"])
    rows = list(s.rows(written, freeze.OUT))
    old_grades = c.consume(old.E / "grades.jsonl.gz", s.OLD_GRADES)
    source = old.receive("sources", s.SOURCE)
    assert source["private"]["reference"] == doc["reference"]
    target = c.consume(compose.DEST / "reference.jsonl.gz", doc["reference"])
    reported = s.rows(doc, grade.LEDGER)
    all_cases = defaultdict(list)
    for i, (original, past, r, ref) in enumerate(
        zip(s.cases(), old_grades, reported, target, strict=True)
    ):
        assert i == r["ordinal"] == past["i"]
        study = original["source"]
        answers = {"predict": past["arms"]["predict"]["roles"]}
        for method in grade.MODELS[:-1]:
            values = []
            for j, v in enumerate(("first", "second")):
                row = rows[2 * i + j]
                assert (row["n"], row["role"], row["source"]) == (
                    i,
                    v,
                    original["images"][v],
                )
                values.extend(single(a, ref[v]) for a in row["arms"][method])
            answers[method] = values
        assert all(r["models"][key]["positions"] == seq for key, seq in answers.items())
        label = original["article"] or original["key"]
        assert r["cluster"] == label
        for name in [study, study + "-" + original["lang"]]:
            all_cases[name].append((label, answers))
    assert set(all_cases) == set(doc["groups"])
    checks = {k: check(v, doc["groups"][k]) for k, v in all_cases.items()}
    lower = {k: v["whole"]["lo"] for k, v in doc["groups"]["four"]["against"].items()}
    gap = doc["groups"]["two"]["scores"]["pair"]["all"] - 143
    assert doc["decision"] == dict(
        question=min(lower["reverse"], lower["before"]) > 0,
        training=lower["change"] > 0,
        eligible=min(lower["predict"], lower["local"]) > 0 and gap >= -7,
    )
    s.finish(
        "check",
        t,
        b,
        result=pin,
        checks=checks,
        verified_decision=doc["decision"],
        intervals=sum(v["intervals"] for v in checks.values()),
        replies=11880,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
