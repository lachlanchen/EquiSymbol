"""Reconstruct each policy, all mixed pairs and bootstrap differences."""

from collections import Counter, defaultdict
from math import ceil, isclose
import sys

import numpy as np
from research.open_reading import corpus as d, reserve as r
from . import actions, calibrate, emit, grade, sources, study as s
from .study import c, old


def independent_cut(plan, cal):
    source = list(s.rows(plan, sources.CAL))
    measurements = list(s.rows(cal, calibrate.LOG))
    keep = {k: defaultdict(list) for k in ("support", "logMass")}
    for item, result in zip(source, measurements, strict=True):
        lang = item["lang"]
        yes = exact(result.get("answer"), item["gold"], lang)
        assert result["uid"] == item["uid"] and result["correct"] == yes
        if yes:
            for key, block in keep.items():
                block[lang].append(result[key])
    bounds = {}
    for name, block in keep.items():
        bounds[name] = min(
            sorted(x, reverse=True)[ceil(92 * len(x) / 100) - 1] for x in block.values()
        )
        assert all(
            100 * sum(v >= bounds[name] for v in x) >= 92 * len(x)
            for x in block.values()
        )
        assert any(
            100 * sum(v > bounds[name] for v in x) < 92 * len(x) for x in block.values()
        )
    assert bounds == cal["cut"]
    return bounds


def exact(word, answers, lang):
    return bool(word) and any(
        d.normalized(z, lang) == d.normalized(word, lang) for z in answers
    )


def labels(plan):
    refs = {y["uid"]: y for y in s.rows(plan, sources.REFERENCES)}
    old_plan = old.read("reservation", s.PAGES)
    for page in old.rows(old_plan, r.REFERENCES):
        for i, query in enumerate(page["values"]):
            key = sources.rank("retention", page["pid"], i)
            assert key not in refs
            refs[key] = dict(
                yes=True, gold=query["gold"], lang=page["lang"], group=page["group"]
            )
    return refs


def recount(doc, expected, cut):
    gold = expected.pop(doc["uid"])
    assert gold["lang"] == doc["lang"] and gold["group"] == doc["group"]
    correct = gold["yes"] and exact(doc.get("answer"), gold["gold"], doc["lang"])
    assert doc["exact"] == correct and doc["yes"] == gold["yes"]
    results = {}
    for name in actions.POLICIES:
        if not doc["valid"]:
            assert doc["decision"][name] is None
            results[name] = (0, 0)
            continue
        release = {
            "support": not doc["support"] < cut["support"],
            "logMass": not doc["logMass"] < cut["logMass"],
            "map": doc["support"] > -doc["logMass"],
            "all": True,
            "none": False,
        }[name]
        assert release == doc["decision"][name]
        results[name] = (int(release), int(correct if release else not doc["yes"]))
    return dict(pair=doc["pair"], title=doc["group"], yes=doc["yes"], results=results)


def uncertainty(rows, name, result):
    if not result["eligible"]:
        return dict(rows=len(rows), intervals=0, maximum_error=0)
    groups = sorted(set(x["title"] for x in rows))
    groups_index = {key: i for i, key in enumerate(groups)}
    draws = np.zeros((10000, len(groups)), dtype=np.int64)
    gen = np.random.Generator(np.random.PCG64(30270217))
    categories = (True, False) if name == "external" else (None,)
    for label in categories:
        here = (
            [groups_index[x["title"]] for x in rows if x["yes"] == label]
            if label is not None
            else list(range(len(groups)))
        )
        draws[:, here] = gen.multinomial(
            len(here), [1 / len(here)] * len(here), size=len(draws)
        )
    state = Counter(x["yes"] for x in rows)
    assert state[True] == result["yes"] and state[False] == result["negative"]
    length = len(groups)
    pairs = defaultdict(list)
    for row in rows:
        pairs[row["pair"]].append(row)
    if name in s.ORIGINS:
        assert all(
            len(pair) == 2 and {item["yes"] for item in pair} == {True, False}
            for pair in pairs.values()
        )
    max_error = 0
    checked = 0
    for policy, original in result["policies"].items():
        answered = sum(x["results"][policy][0] for x in rows)
        yes, no = [
            sum(x["results"][policy][1] for x in rows if x["yes"] == label)
            for label in (True, False)
        ]
        assert (answered, yes, no) == (
            original["answers"],
            original["accepted_correct"],
            original["correct_declines"],
        )
        if name in s.ORIGINS:
            assert (
                sum(
                    all(x["results"][policy][1] for x in couple)
                    for couple in pairs.values()
                )
                == original["pairs"]
            )
        if policy == "support":
            continue
        # Rebuild from integer counts. Per bootstrap sample combine the
        # two class rates directly, separately from the weighted estimator.
        n = np.zeros((length, 6), dtype=np.int64)
        for item in rows:
            ix = groups_index[item["title"]]
            col = 0 if item["yes"] else 2
            n[ix, col : col + 2] += [
                item["results"]["support"][1] - item["results"][policy][1],
                1,
            ]
        if name in s.ORIGINS:
            for pair in pairs.values():
                n[groups_index[pair[0]["title"]], 4:] += [
                    int(all(y["results"]["support"][1] for y in pair))
                    - int(all(y["results"][policy][1] for y in pair)),
                    1,
                ]
        a, b, c0, e, u, v = np.vstack([n.sum(0), draws @ n]).T
        metrics = dict(positive=a / b)
        if (e > 0).all():
            metrics.update(negative=c0 / e, balanced=(a / b + c0 / e) / 2)
        if (v > 0).all():
            metrics["pair"] = u / v
        for what, z in metrics.items():
            old = result["support_minus"][policy][what]
            for found, want in zip(
                np.r_[z[0], np.percentile(z[1:], [2.5, 97.5])],
                [old["value"], *old["ci"]],
                strict=True,
            ):
                assert isclose(found, want, abs_tol=1e-12, rel_tol=0)
                max_error = max(max_error, float(abs(found - want)))
            checked += 1
    return dict(rows=len(rows), intervals=checked, maximum_error=max_error)


def main(pin):
    t, b = s.begin(
        "audit",
        s.R / "check.py",
        s.R / "grade.py",
        s.R / "calibrate.py",
        s.R / "actions.py",
        s.R / "emit.py",
        s.R / "sources.py",
        old.R / "corpus.py",
        c.check(s.path("score"), pin),
    )
    scored = s.read("score", pin)
    output = s.read("outputs", scored["outputs"])
    plan = s.read("reservation", output["reservation"])
    limits = independent_cut(plan, s.read("calibration", output["calibration"]))
    assert limits == output["cut"] == scored["cut"]
    expected = labels(plan)
    verified = defaultdict(list)
    for v, x in zip(
        s.rows(scored, grade.DETAIL), s.rows(output, emit.LOG), strict=True
    ):
        assert all(v[k] == y for k, y in x["case"].items())
        assert all(
            v[k] == x.get(k) for k in ("packet", "decision", "support", "logMass")
        )
        assert v["valid"] == (x["status"] == "chosen")
        verified[v["source"]].append(
            recount(dict(v, answer=x.get("answer")), expected, limits)
        )
    assert not expected
    summary = {
        name: uncertainty(rows, name, scored["results"][name])
        for name, rows in verified.items()
    }
    print(summary, flush=True)
    s.finish(
        "audit",
        t,
        b,
        score=pin,
        summary=summary,
        cases=sum(x["rows"] for x in summary.values()),
        intervals=sum(x["intervals"] for x in summary.values()),
        decision=scored["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
