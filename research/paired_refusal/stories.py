"""Grade a changed answerability label across two accounts of the same plot."""

from collections import Counter, defaultdict
import sys
import numpy as np
from research.continuing_ink.grade import normal
from . import study as s, movies, survey
from .study import c

COLUMNS = (
    "answer",
    "refusal",
    "both",
    "any_answer",
    "declined_both",
    "failure",
    "failed_views",
    "wrong_decline",
    "wrong_answer",
)
TRIALS = 10000


def pair(rows, key, arm):
    target = [bool(key[k]["answers"]) for k in movies.SIDES]
    assert sum(target) == 1
    i = target.index(True)
    ans, neg = rows[i], rows[1 - i]

    def response(item):
        if "error" in item:
            return "unavailable", None
        p = item["parts"][arm]
        if p["response"] is None:
            assert p["gate"]["declined"]
            return "decline", None
        out = p["response"]
        assert not p["gate"]["declined"] and out["stop"] == "complete"
        return "answer", out["output"]["text"]

    action, proposal = response(ans)
    other, _ = response(neg)
    correct = bool(
        proposal
        and proposal.strip()
        and normal(proposal) in [normal(x) for x in key[movies.SIDES[i]]["answers"]]
    )
    withheld = other == "decline"
    return dict(
        answer=int(correct),
        refusal=int(withheld),
        both=int(correct and withheld),
        any_answer=int(action == "answer" or other == "answer"),
        declined_both=int(action == "decline" and withheld),
        failure=int("error" in ans or "error" in neg),
        failed_views=int("error" in ans) + int("error" in neg),
        wrong_decline=int(action == "decline"),
        wrong_answer=int(other == "answer"),
    )


def grade(sources, closure):
    # The labels are opened only after all scores, proposals and ink are sealed.
    assert closure["verified"] and closure["records"] == sources["questions"] * 4
    for name in closure["files"]:
        s.file(closure, name)
    ready = list(s.rows(closure, movies.OUT))
    for t, x in enumerate(s.rows(sources, survey.IDS)):
        for j in range(4):
            r = ready[t * 4 + j]
            assert r["movie"] == x["movie"] and r["id"] == x["id"]
            assert (
                r["mode"] == ("typed", "pictured")[j // 2]
                and r["side"] == movies.SIDES[j % 2]
            )
    targets = list(s.rows(sources, survey.F + "labels.jsonl.gz"))
    assert len(targets) == sources["questions"]
    for t, k in enumerate(targets):
        good = k["first"]["answers"]
        assert bool(good) != bool(k["second"]["answers"])
        assert k["first"]["no"] == bool(k["second"]["answers"])
        assert k["second"]["no"] == bool(good)
        for j in range(2):
            start = t * 4 + 2 * j
            a, b = ready[start : start + 2]
            assert (
                a["movie"] == b["movie"] == k["movie"] and a["id"] == b["id"] == k["id"]
            )
            p = movies.SIDES[0 if good else 1]
            progress = {which: pair((a, b), k, which) for which in movies.ARMS}
            assert progress["paired"]["answer"] <= progress["page"]["answer"]
            assert progress["paired"]["refusal"] >= progress["page"]["refusal"]
            yield dict(
                movie=k["movie"], id=k["id"], supported=p, mode=a["mode"], **progress
            )


def report(rows, seed=s.SEED, trials=TRIALS):
    rng = np.random.Generator(np.random.PCG64(seed))
    result = {}
    for mode in ("typed", "pictured"):
        for side in ("all", *movies.SIDES):
            sets = defaultdict(list)
            for r in rows:
                if r["mode"] == mode and (side == "all" or r["supported"] == side):
                    sets[r["movie"]].append(r)
            record = dict(
                questions=sum(map(len, sets.values())),
                films=len(sets),
                totals={},
                estimates=None,
            )
            result[mode + "_" + side] = record
            if not sets:
                continue
            for arm in movies.ARMS:
                record["totals"][arm] = {
                    c: sum(r[arm][c] for m in sets.values() for r in m) for c in COLUMNS
                }
            record["transitions"] = dict(
                Counter(
                    str(r["page"]["both"]) + str(r["paired"]["both"])
                    for m in sets.values()
                    for r in m
                )
            )
            if len(sets) < 24:
                continue
            rowsum = np.asarray(
                [
                    [len(m)]
                    + [
                        sum(y[k][c] for y in m)
                        for k in movies.ARMS
                        for c in COLUMNS[:3]
                    ]
                    for m in sets.values()
                ]
            )
            draws = rng.integers(len(sets), size=(trials, len(sets)))
            freq = np.vstack([rowsum.sum(0), rowsum[draws].sum(1)])
            data = freq[:, 1:] / freq[:, :1]

            def ci(x):
                lo, hi = np.quantile(x[1:], [0.025, 0.975])
                return [float(x[0]), float(lo), float(hi)]

            record["estimates"] = {
                k: dict(
                    page=ci(data[:, i]),
                    paired=ci(data[:, i + 3]),
                    change=ci(data[:, i + 3] - data[:, i]),
                )
                for i, k in enumerate(COLUMNS[:3])
            }
    return result


def main(pin):
    t, b = s.begin(
        "stories",
        s.R / "stories.py",
        s.R / "movies.py",
        s.R / "survey.py",
        "research/continuing_ink/grade.py",
    )
    sealed = s.read("responses", pin)
    panel = s.read("survey", sealed["survey"])
    rows = list(grade(panel, sealed))
    assert len(rows) == 2 * panel["questions"]
    data = c.rows(s.W / "tally.gz", rows)
    result = report(rows)
    for k in ("typed_all", "pictured_all"):
        print(k, result[k]["totals"], flush=True)
    s.finish(
        "stories",
        t,
        b,
        verified=True,
        responses=pin,
        survey=sealed["survey"],
        files={"tally.gz": data},
        results=result,
        seed=s.SEED,
        trials=TRIALS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
