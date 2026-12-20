"""Official per-turn scores on the fixed CoQA conversation panel."""

from __future__ import annotations
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from statistics import mean
import sys

import numpy as np

from research.visual_dialogue import common as c
from . import data, emit

OFFICIAL = "d42f70d686abc724a9169947a487f4509087ee69804277cc73950682cb700b4d"
SEED = 1200358


def reopen(pin):
    # Open only the frozen receipts and packet archives until all pass.
    full = c.read(data.E / "freeze.json", pin)
    c.verify(full["bindings"])
    stories, _ = data.panel(full["panel"])
    if set(full["arms"]) != set(emit.ARMS):
        raise ValueError("Incomplete comparison")
    rows = {}
    for arm, digest in full["arms"].items():
        meta, calls, z = emit.get(arm, digest)
        assert (
            meta["panel"] == full["panel"]
            and full["bindings"][str(emit.path(arm)[0])] == digest
        )
        assert emit.restore(z, stories, calls, meta) == full["comparisons"][arm]
        rows[arm] = calls
    return full, stories, rows


def original(full, stories):
    info = c.read(data.PUBLIC, full["panel"])
    addresses = list(c.consume(data.PRIVATE / "addresses.jsonl.gz", info["addresses"]))
    release = c.check(data.RAW / "dev-official.json", data.DEV)
    docs = c.read(release)["data"]
    keys = []
    for ref, story in zip(addresses, stories, strict=True):
        doc = docs[ref["source_row"]]
        assert doc["id"] == ref["key"] and ref["id"] == story["id"] == data.address(
            doc["id"]
        )
        assert (
            doc["source"] == story["domain"]
            and c.digest(doc["story"]) == story["text_sha256"]
        )
        for i, q in enumerate(story["questions"]):
            assert q["turn"] == doc["questions"][i]["turn_id"] == i + 1
            assert q["text_sha256"] == c.digest(doc["questions"][i]["input_text"])
        keys.append(doc["id"])
    assert len(set(keys)) == 100
    script = c.check(data.RAW / "official_eval.py", OFFICIAL)
    spec = spec_from_file_location("coqa_official", script)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return keys, module.CoQAEvaluator(str(release))


def scored(evaluator, key, row):
    record = row.get("record", {})
    text = record.get("text")
    usable = bool(
        record.get("valid") and text and text.strip() and record["stop"] in c.STOP
    )
    score = (
        evaluator.compute_turn_score(key, row["turn"] + 1, text)
        if usable
        else {"em": 0.0, "f1": 0.0}
    )
    return dict(
        **score,
        usable=usable,
        missing=row["unavailable"],
        stop=record.get("stop", "unavailable"),
        decisions=len(record.get("feedback", ())),
    )


def match(x, y):
    if x["unavailable"] or y["unavailable"]:
        return False
    return (
        x["packet"] == y["packet"]
        and x["marks"] == y["marks"]
        and x["record"]["stop"] == y["record"]["stop"]
        and x["record"]["feedback"] == y["record"]["feedback"]
    )


def four(run, carry):
    # The two paths share exactly the terminal first answer.
    return [run["rows"][0], *(run["rows"][4:7] if carry else run["rows"][1:4])]


def one(evaluator, key, story, result):
    assert story["id"] == result["id"]
    calls = {s["reuse"]: s for s in result["runs"]}
    cached = calls[True]
    row = dict(
        id=story["id"],
        ordinal=story["ordinal"],
        domain=story["domain"],
        changed=sum(
            not match(x, y)
            for x, y in zip(
                four(cached, False)[1:], four(cached, True)[1:], strict=True
            )
            if not (x["unavailable"] or y["unavailable"])
        ),
    )
    for carry, arm in enumerate(("independent", "follow")):
        times = four(cached, carry)
        assert len(times) == 4
        row[arm] = [scored(evaluator, key, z) for z in times]
    if False in calls:
        fresh = calls[False]

        def clock(run):
            independent = four(run, False)
            return dict(
                full_s=run["full_s"],
                open_s=run["open_s"],
                first_s=run["open_s"] + run["turn_s"][0],
                later_s=sum(run["turn_s"][1:]),
                decisions=sum(len(t["record"]["feedback"]) for t in independent),
            )

        row["matched"] = dict(
            cached=clock(cached),
            fresh=clock(fresh),
            same=[
                match(a, b)
                for a, b in zip(cached["rows"][:4], fresh["rows"][:4], strict=True)
            ],
            history=[
                match(a, b)
                for a, b in zip(cached["rows"][4:], fresh["rows"][4:], strict=True)
            ]
            if story["index"] == 0
            else [],
            cached_first=result["runs"][0]["reuse"],
        )
    return row


def interval(samples):
    x = np.asarray(samples, dtype=np.float64)
    r = np.random.Generator(np.random.PCG64(SEED))
    draws = r.integers(len(x), size=(10000, len(x)))
    lo, hi = np.quantile(x[draws].mean(axis=1), [0.025, 0.975])
    return dict(
        n=len(samples),
        mean=float(x.mean()),
        ci=[float(lo), float(hi)],
        wins=int((x > 0).sum()),
        ties=int((x == 0).sum()),
        losses=int((x < 0).sum()),
    )


def timing(records):
    rows = [r["matched"] for r in records if "matched" in r and r["ordinal"] != 0]
    startup = records[0]["matched"]
    assert len(rows) == 24 and records[0]["ordinal"] == 0

    def summary(which):
        return dict(
            seconds={
                k: sum(z[which][k] for z in rows)
                for k in ("full_s", "open_s", "first_s", "later_s")
            },
            decisions=sum(z[which]["decisions"] for z in rows),
        )

    equal = [b for z in rows for b in z["same"]]
    warm = [z for z in rows if all(z["same"])]
    follow = [b for r in records if "matched" in r for b in r["matched"]["history"]]
    assert len(equal) == 96 and len(follow) == 15
    saved = interval([z["fresh"]["full_s"] - z["cached"]["full_s"] for z in rows])
    fresh = summary("fresh")
    reuse = summary("cached")
    complete = all(equal)
    return dict(
        startup=startup,
        paired=len(rows),
        cached_first=sum(z["cached_first"] for z in rows),
        cached=reuse,
        fresh=fresh,
        requests=len(equal),
        same=sum(equal),
        identical_stories=len(warm),
        exact_reuse=complete,
        history=dict(requests=len(follow), same=sum(follow)),
        ratio=fresh["seconds"]["full_s"] / reuse["seconds"]["full_s"],
        saved_s=saved,
        passes=(sum(equal) >= 0.99 * len(equal) and saved["ci"][0] > 0),
    )


def average(t):
    return dict(
        n=len(t),
        em=mean(r["em"] for r in t),
        f1=mean(r["f1"] for r in t),
        stops=dict(Counter(r["stop"] for r in t)),
        decisions=sum(r["decisions"] for r in t),
        missing=sum(r["missing"] for r in t),
        usable=sum(r["usable"] for r in t),
    )


def summarize(rows, arm):
    group = [r[arm] for r in rows]
    return dict(
        stories=len(rows),
        all_four_exact=sum(all(z["em"] == 1 for z in story) for story in group),
        by_position=[average(g) for g in zip(*group, strict=True)],
        later=average([q for case in group for q in case[1:]]),
        all=average([q for case in group for q in case]),
    )


def paired(x, a, y, b):
    assert [t["id"] for t in x] == [t["id"] for t in y]

    def delta(left, right, metric):
        return mean(u[metric] for u in left[a][1:]) - mean(
            u[metric] for u in right[b][1:]
        )

    return {
        score: interval(
            [delta(left, right, score) for left, right in zip(x, y, strict=True)]
        )
        for score in ("em", "f1")
    }


def report(log):
    arms = {}
    comparisons = {}
    for name, rows in log.items():
        regions = {
            "all": rows,
            **{k: [r for r in rows if r["domain"] == k] for k in data.DOMAINS},
        }
        assert all(len(regions[k]) == 20 for k in data.DOMAINS)
        arms[name] = dict(
            timing=timing(rows),
            changed=sum(r["changed"] for r in rows),
            **{
                arm: {k: summarize(g, arm) for k, g in regions.items()}
                for arm in ("follow", "independent")
            },
        )
        comparisons[name + "_follow_minus_independent"] = paired(
            rows, "follow", rows, "independent"
        )
    comparisons["predict_minus_untouched"] = paired(
        log["predict"], "follow", log["untouched"], "follow"
    )
    passes = all(
        comparisons[k]["f1"]["ci"][0] > 0
        for k in ("predict_minus_untouched", "predict_follow_minus_independent")
    )
    return dict(arms=arms, contrasts=comparisons, passes=passes, seed=SEED)


def main(pin):
    t = c.start()
    full, stories, rows = reopen(pin)
    keys, evaluator = original(full, stories)
    log = {
        arm: [
            one(evaluator, k, s, q)
            for k, s, q in zip(keys, stories, records, strict=True)
        ]
        for arm, records in rows.items()
    }
    result = report(log)
    ledger = c.rows(
        data.W / "turns.jsonl.gz", ({"arm": a, **r} for a in emit.ARMS for r in log[a])
    )
    c.verify(full["bindings"])
    result.update(
        freeze=pin,
        ledger=ledger,
        dev=data.DEV,
        official=OFFICIAL,
        bindings=c.pins([data.R / "grade.py"]),
        cost=c.cost(t),
    )
    print(
        "result",
        c.save(data.E / "result.json", result),
        result["passes"],
        result["contrasts"],
        flush=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
