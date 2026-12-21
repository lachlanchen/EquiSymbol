"""Evaluate all questions before comparing time for a complete page."""

import math
import sys
import numpy as np

from research.open_sheet import study as prior, assess as old
from research.reading_field import mark
from equisymbol.visual_dialogue import site_estimator as policy
from . import study as s, audit
from .study import c

LABELS = ("prior1280", "prior2560", "shared2560")
ALL = policy.MODES + LABELS
PRIMARY = "response"
LEDGER = s.W / "scores.jsonl.gz"
REPS = 10000


def draws(n, reps):
    x = np.random.Generator(np.random.PCG64(s.SEED)).integers(0, n, (reps, n))
    return np.stack([np.bincount(r, minlength=n) for r in x]).astype(np.float64)


def assess(page, series, base, original, refs, previous):
    assert page["n"] == len(series) == base["n"] and page["rgb"] == base["rgb"]
    arms = page["arms"]
    questions = []
    for j, x in enumerate(series):
        i = x["index"]
        assert original[i]["id"] == x["id"]
        outs = {k: v["replies"][j]["output"] for k, v in arms.items()}
        for lab, key in zip(LABELS[:2], ("full1280", "full2560"), strict=True):
            outs[lab] = original[i]["arms"][key]["output"]
        shared = base["arms"]["open"]["replies"][j]
        assert shared["id"] == x["id"]
        outs["shared2560"] = shared["output"]
        assert all(v["replies"][j]["id"] == x["id"] for v in arms.values())
        scores = {k: mark.grade(out["record"], refs[i]) for k, out in outs.items()}
        assert scores["prior1280"] == previous[i]["scores"]["full1280"]
        assert scores["prior2560"] == previous[i]["scores"]["full2560"]
        changes = {
            k: old.difference(outs[PRIMARY], v) for k, v in outs.items() if k != PRIMARY
        }
        repeat = old.difference(outs["full"], outs["shared2560"])
        questions.append(
            dict(i=i, id=x["id"], scores=scores, changes=changes, repeat=repeat)
        )
    times = {k: a["regular_s"] + a["close_s"] for k, a in arms.items()}
    budget = {k: len(a["details"]["keep"]) for k, a in arms.items()}
    storage = {k: a["memory"]["bytes"] for k, a in arms.items()}
    keep = {k: set(a["details"]["keep"]) for k, a in arms.items()}
    changed = {k: len(keep[PRIMARY] - keep[k]) for k in policy.THIN[1:]}
    return dict(
        page=page["page"],
        questions=questions,
        scan=page["scan_s"],
        n=page["n"],
        times=times,
        prepare={k: v["open_s"] for k, v in arms.items()},
        archive=page["archive_s"],
        kv=storage,
        retained=budget,
        replaced=changed,
    )


def join(verified):
    check, files = s.load("verified", verified)
    release, bound = s.load("answers", check["answers"])
    assert bound.items() <= files.items() and check["regular"] == 19607
    # Close all byte ledgers before any benchmark answer file is read.
    for _ in audit.archive(release):
        pass
    prev, _ = prior.load("recount", release["prior"])
    earlier, _ = prior.load("result", prev["result"])
    _, _, base, series, archive, refs, old_scores = old.joined(earlier["verified"])
    files |= s.code("assess") | c.pins(
        [prior.R / "assess.py", prior.path("result"), prior.path("verified")]
    )
    ledger = []
    for _, rows, _ in audit.archive(release):
        for row in rows:
            i = len(ledger)
            assert i == row["page"]
            ledger.append(assess(row, series[i], base[i], archive, refs, old_scores))
    assert len(ledger) == len(series) == 500 and sum(x["n"] for x in ledger) == 2801
    return check, files, ledger


def quality(pages, samples):
    qs = [q for p in pages for q in p["questions"]]
    scores = {}
    diffs = {}
    n = len(qs)
    for a in ALL:
        item = [q["scores"][a] for q in qs]
        vector = {
            m: sum(int(x[m]) for x in item)
            for m in ("exact", "literal", "stop", "empty", "invalid")
        }
        vector["anls"] = math.fsum(x["anls"] for x in item) / n
        vector["all_exact"] = sum(
            all(q["scores"][a]["exact"] for q in p["questions"]) for p in pages
        )
        scores[a] = vector
        if a == PRIMARY:
            continue
        effects = {}
        for m in ("anls", "exact"):

            def pairs(part):
                return [q["scores"][PRIMARY][m] - q["scores"][a][m] for q in part]

            raw = pairs(qs)
            e = old.paired(
                [(math.fsum(pairs(p["questions"])), p["n"]) for p in pages], samples
            )
            effects[m] = dict(
                e, gains=sum(x > 0 for x in raw), losses=sum(x < 0 for x in raw)
            )
        effects["changes"] = {
            k: sum(q["changes"][a][k] for q in qs) for k in qs[0]["changes"][a]
        }
        diffs[a] = effects
    return dict(
        pages=len(pages),
        questions=n,
        scores=scores,
        contrasts=diffs,
        full_replay={k: sum(q["repeat"][k] for q in qs) for k in qs[0]["repeat"]},
    )


def costs(pages, samples):
    n = sum(p["n"] for p in pages)
    optical = math.fsum(p["scan"] for p in pages)
    costs = {}
    for arm in policy.MODES:
        total = math.fsum(p["times"][arm] for p in pages)
        data = dict(
            total=total,
            per_question=total / n,
            with_scan=(total + optical) / n,
            prepare=math.fsum(p["prepare"][arm] for p in pages),
            mean_sites=math.fsum(p["retained"][arm] for p in pages) / len(pages),
            mean_kv=math.fsum(p["kv"][arm] for p in pages) / len(pages),
            peak_kv=max(p["kv"][arm] for p in pages),
        )
        if arm != PRIMARY:
            for key, extra in (("speed", False), ("end_to_end", True)):
                pairs = [
                    (
                        p["times"][arm] + extra * p["scan"],
                        p["times"][PRIMARY] + extra * p["scan"],
                    )
                    for p in pages
                ]
                data[key] = old.paired(pairs, samples)
        costs[arm] = data
    return dict(
        pages=len(pages),
        questions=n,
        arms=costs,
        scan=optical,
        archive=math.fsum(p["archive"] for p in pages),
    )


def summarize(rows, errors, reps=REPS, timed=s.TIMED):
    samples = draws(len(rows), reps)
    answers = quality(rows, samples)
    totals = costs(rows, samples)
    matched = costs(rows[:timed], draws(timed, reps))

    def low(a):
        return answers["contrasts"][a]["anls"]["interval"][0]

    def faster(a):
        return matched["arms"][a]["speed"]["interval"][0] > 1

    criteria = {a: low(a) > 0 for a in policy.THIN[1:]}
    gates = dict(
        over_small=low("small") > 0,
        over_intermediate=low("intermediate") > 0,
        vs_full=low("full") > -0.01,
        faster_intermediate=faster("intermediate"),
        faster_full=faster("full"),
        repeats=errors == 0,
    )
    common = {a: sum(x["replaced"][a] == 0 for x in rows) for a in policy.THIN[1:]}
    return dict(
        quality=answers,
        all_costs=totals,
        matched=matched,
        unchanged=common,
        isolation_errors=errors,
        evidence=criteria,
        response_effect=all(criteria.values()),
        gates=gates,
        recommend=all(gates.values()),
        draws=reps,
        seed=s.SEED,
    )


def main(verified):
    tick = s.start("result")
    check, bound, rows = join(verified)
    outcome = summarize(rows, check["isolation_errors"])
    assert outcome["matched"]["questions"] == 398
    scores = outcome["quality"]["scores"]
    assert scores["prior2560"]["exact"] == 2227 and scores["prior1280"]["exact"] == 2098
    ledger = c.rows(LEDGER, rows)
    s.publish("result", tick, bound, verified=verified, ledger=ledger, **outcome)


if __name__ == "__main__":
    main(*sys.argv[1:])
