"""Replay the free answers and require that both pictured inputs matter."""

from collections import Counter, defaultdict
from math import fsum, isclose
import sys
import unicodedata

import numpy as np

from . import common as c

MODELS = ("untouched", "answers", "predict")
PHOTO, OTHER, TYPED = "photograph", "replacement", "typed"
PAIRS = {"reading", "book"}


def views(task):
    return (PHOTO, OTHER, TYPED) if task in {"reading", "wmt22"} else (PHOTO, OTHER)


def normalized(task, value):
    if value is None:
        return ""
    if task in {"reading", "wmt22"}:
        return "".join(x for x in value if not x.isspace())
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def translation(a, b):
    # Count runs by starting character with a separate denominator at each order.
    def indexed(s, k):
        return Counter(zip(*(s[i:] for i in range(k))))

    n = min(6, len(a), len(b))
    strength = []
    coverage = []
    for k in range(1, n + 1):
        obs = indexed(a, k)
        ref = indexed(b, k)
        z = sum(min(freq, ref[g]) for g, freq in obs.items())
        strength.append(z / sum(obs.values()))
        coverage.append(z / sum(ref.values()))
    # Use the same summation order for deciding exact ties.
    if not any(strength):
        return 0.0
    p = sum(strength) / n
    r = sum(coverage) / n
    return 5 * p * r / (4 * p + r)


def read_all(pin, freeze):
    grade = c.closed("result.json", pin)
    assert (
        grade["freeze"] == freeze
        and grade["seed"] == 1200356
        and grade["draws"] == 10000
    )
    lock = c.closed("freeze.json", freeze)
    assert set(lock["arms"]) == set(MODELS)
    cases = c.roster(lock["panel"])
    assert len(cases) == 1165
    expected = {(r["id"], v): r for r in cases for v in views(r["task"])}
    assert len(expected) == 3271
    answers = {}
    for model in MODELS:
        root = c.W / "replies" / model
        manifest = c.closed(f"replies/{model}.json", lock["arms"][model])
        assert manifest["arm"] == model and manifest["requests"] == 3271
        assert manifest["bindings"][str(c.E / "panel.json")] == lock["panel"]
        for file in ("responses.jsonl.gz", "runtime.jsonl.gz", "pictures.zip"):
            c.check(root / file, manifest["files"][file])
        address = "responses.jsonl.gz"
        output = {}
        for item in c.consume(root / address, manifest["files"][address]):
            view = item["view"]
            ident = (item["id"], view)
            row = expected[ident]
            assert ident not in output
            assert item["page"] == row["replacement" if view == OTHER else "page_rgb"]
            assert item["question"] == (
                c.digest(row["question"]) if view == TYPED else row["question_rgb"]
            )
            q = item["record"]
            assert q["valid"] == (
                q["text"] is not None and q["stop"] in ("close", "stop")
            )
            output[ident] = q
        assert expected.keys() == output.keys()
        answers[model] = output
    reference = "references.jsonl.gz"
    labels = c.read(c.E / "panel.json", lock["panel"])["private"][reference]
    truth = list(c.consume(c.W / reference, labels))
    scores = list(c.consume(c.W / "scores.jsonl.gz", grade["scores"]))
    items = []
    for row, refs, proof in zip(cases, truth, scores, strict=True):
        key = row["id"]
        task = row["task"]
        assert refs["id"] == proof["id"] == key
        gold = {normalized(task, v) for v in refs["answers"]}
        assert gold and "" not in gold
        seats = {}
        for arm in MODELS:
            for view in views(task):
                q = answers[arm][key, view]
                text = normalized(task, q["text"])
                ok = q["valid"] and text in gold
                value = float(ok)
                if task == "wmt22" and q["valid"]:
                    assert len(gold) == 1
                    value = translation(text, next(iter(gold)))
                old = proof["scores"][arm][view]
                assert isclose(old["score"], value, abs_tol=1e-14, rel_tol=0.0)
                assert (old["exact"], old["output"], old["clean"]) == (
                    ok,
                    q["visible"],
                    q["valid"],
                )
                seats[arm, view] = dict(text=text, hit=ok, value=value, raw=q)
        items.append(dict(case=row, gold=gold, out=seats))
    return grade, items


def ci(d):
    delta = np.asarray(d, dtype=np.float64)
    rng = np.random.default_rng(1200356)
    # Split into modest chunks. Preserve the sequence of sampled families.
    series = np.concatenate(
        [rng.choice(delta, size=(500, len(d))).mean(1) for _ in range(20)]
    )
    lower, upper = np.quantile(series, [0.025, 0.975])
    return dict(
        n=len(d),
        mean=float(delta.mean()),
        lower=float(lower),
        upper=float(upper),
        wins=int(np.count_nonzero(delta > 0)),
        losses=int(np.count_nonzero(delta < 0)),
        ties=int(np.count_nonzero(delta == 0)),
    )


def test_view(task, cohort, model, view, checks):
    seats = [x["out"][model, view] for group in cohort.values() for x in group]
    raw = [s["raw"] for s in seats]
    changed = sum(
        x["out"][model, view]["raw"]["visible"]
        != x["out"][model, PHOTO]["raw"]["visible"]
        for group in cohort.values()
        for x in group
    )
    scores = [s["value"] for s in seats]
    summary = dict(
        exact=sum(s["hit"] for s in seats),
        clean=sum(r["valid"] for r in raw),
        glyphs=sum(r["size"] for r in raw),
        feedback=sum(len(r["feedback"]) for r in raw),
        stops=dict(Counter(r["stop"] for r in raw)),
        changed=changed,
        blank=sum(not (r["text"] or "").strip() for r in raw),
        malformed=sum(r["text"] is None for r in raw),
        score=fsum(scores) / len(seats),
    )

    def family(group):
        vals = [x["out"][model, view] for x in group]
        if task in PAIRS:
            assert len(vals) == 2
            return float(all(x["hit"] for x in vals))
        return fsum(s["value"] for s in vals) / len(vals)

    per = np.array([family(g) for g in cohort.values()])
    summary["family_mean"] = fsum(per) / len(per)
    if task in PAIRS:
        summary["both"] = int(per.sum())
        summary["different"] = sum(
            len({r["out"][model, view]["raw"]["visible"] for r in g}) == 2
            for g in cohort.values()
        )
    match(summary, checks)
    return per


def match(found, original):
    assert set(found) == set(original)
    for k, val in found.items():
        expected = original[k]
        if isinstance(val, float):
            assert isclose(val, expected, rel_tol=0.0, abs_tol=1e-13), (
                k,
                val,
                expected,
            )
        else:
            assert val == expected, (k, val, expected)


def assay(group, arm):
    assert len(group) == 2 and {r["case"]["slot"] for r in group} == {0, 1}
    first, second = group
    turns = [r["out"][arm, PHOTO] for r in group]
    hits = [t["hit"] for t in turns]
    also = [
        t["raw"]["valid"] and t["text"] in group[1 - i]["gold"]
        for i, t in enumerate(turns)
    ]
    correct = all(hits)
    targeted = correct and not any(also)
    grounded = targeted and not any(x["out"][arm, OTHER]["hit"] for x in group)
    equal = turns[0]["raw"]["visible"] == turns[1]["raw"]["visible"]
    flags = dict(
        both=int(correct),
        distinct_credit=int(targeted),
        two_inputs=int(grounded),
        overlap=int(bool(first["gold"] & second["gold"])),
        same_picture=int(equal),
        errors=0,
        other_question=0,
        unfinished=0,
        malformed=0,
        errors_with_same_picture=0,
    )
    for i, answer in enumerate(turns):
        if not hits[i]:
            flags["errors"] += 1
            flags["other_question"] += int(also[i])
            flags["unfinished"] += int(answer["raw"]["stop"] not in ("stop", "close"))
            flags["malformed"] += int(answer["raw"]["text"] is None)
            flags["errors_with_same_picture"] += int(equal)
    return flags


def crossed(cohort):
    out = {}
    passing = {}
    for model in MODELS:
        rows = [assay(g, model) for g in cohort.values()]
        passing[model] = np.array([r["two_inputs"] for r in rows])
        out[model] = {k: sum(v[k] for v in rows) for k in rows[0]}
    out["comparisons"] = {
        a + "-" + b: ci(passing[a] - passing[b])
        for i, a in enumerate(MODELS)
        for b in MODELS[:i]
    }
    return out


def audit(task, items, reference):
    by = {}
    for i in items:
        by.setdefault(i["case"]["family"], []).append(i)
    assert reference["families"] == len(by) and len(items) == reference["n"]
    score = {}
    planes = views(task)
    for m in MODELS:
        for v in planes:
            score[m, v] = test_view(task, by, m, v, reference["metrics"][m][v])
    contrasts = {}
    for i, left in enumerate(MODELS):
        for v in planes:
            if v != PHOTO:
                contrasts[f"{left}/photograph-{v}"] = (
                    score[left, PHOTO] - score[left, v]
                )
            for right in MODELS[:i]:
                contrasts[f"{left}-{right}/{v}"] = score[left, v] - score[right, v]
    assert reference["paired"].keys() == contrasts.keys()
    for k, a in contrasts.items():
        match(ci(a), reference["paired"][k])
    out = dict(n=len(items), families=len(by), intervals=len(contrasts))
    if task in PAIRS:
        out["pair_controls"] = crossed(by)
    if TYPED in planes:
        modal = {}
        for m in MODELS:
            yes = [
                (r["out"][m, PHOTO]["hit"], r["out"][m, TYPED]["hit"]) for r in items
            ]
            modal[m] = dict(
                both=yes.count((True, True)),
                pictured_only=yes.count((True, False)),
                typed_only=yes.count((False, True)),
                neither=yes.count((False, False)),
            )
        out["typed_exact"] = modal
    return out


def main(protocol, result, freeze):
    start = c.start()
    path = c.E / "controls.json"
    if path.exists():
        raise FileExistsError(path)
    keys = {
        str(c.E / "controls.md"): protocol,
        str(c.E / "result.json"): result,
        str(c.E / "freeze.json"): freeze,
        **c.pins([c.R / "controls.py"]),
    }
    c.verify(keys)
    grade, items = read_all(result, freeze)
    groups = defaultdict(list)
    for item in items:
        case = item["case"]
        task = case["task"]
        name = task + "/" + case["subset"]
        groups[name].append(item)
        if task in PAIRS:
            groups[task].append(item)
        if task == "reading":
            groups[task + "/" + case["language"]].append(item)
        if task == "wmt22":
            groups[name + "/" + case["genre"]].append(item)
    assert set(groups) == set(grade["metrics"])
    values = {
        k: audit(g[0]["case"]["task"], g, grade["metrics"][k])
        for k, g in groups.items()
    }
    n = sum(len(item["out"]) for item in items)
    checks = sum(v["intervals"] for v in values.values())
    c.verify(keys)
    assert n == 9813
    print(
        "recount",
        n,
        checks,
        c.save(
            path,
            dict(
                bindings=keys,
                outputs=n,
                intervals=checks,
                groups=values,
                cost=c.cost(start),
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
