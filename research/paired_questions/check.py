"""Question and control recount with raw private decisions and training screen."""

import sys
import numpy as np
from research.question_alphabet.check import contrasts
from research.direct_questions import check, study as prior
from . import study as s, grade, emit, panel
from .study import c


def intervals(hits, block, weights):
    ok = True
    errors = []
    for lang in ("en", "zh_cn", "zh_tw"):
        for view in ("typed", "picture"):
            section = block[lang][view]
            data = []
            for arm in ("original", "input", "output", "both"):
                x = np.array([hits[k, lang, view, arm] for k in range(256)])
                d = section["summary"][arm]["all"]
                assert tuple(x[:, :3].sum(0)) == (d["whole"], d["occurrence"], d["eos"])
                assert abs(x[:, 3].mean() - d["f1"]) < 1e-10
                data.append(x[:, 0].astype(int))
            for name, change in contrasts(*data).items():
                items = weights @ change
                lo, hi = np.percentile(items / 256, [2.5, 97.5])
                record = section["paired"][name]
                n = int(sum(change))
                assert (
                    record["sum"] == n
                    and record["positive"] == sum(change > 0)
                    and record["negative"] == sum(change < 0)
                )
                errors.extend(
                    (
                        abs(n / 256 - record["difference"]),
                        abs(lo - record["low"]),
                        abs(hi - record["high"]),
                    )
                )
                if name == "both-original":
                    ok = bool(ok and (lo > 0 if lang == "zh_tw" else n >= -12))
    assert len(errors) == 108 and max(errors) < 1e-12
    return ok, max(errors)


def main(pin):
    t, b = s.begin(
        "check",
        *grade.CODE,
        s.R / "check.py",
        prior.R / "check.py",
        "research/question_alphabet/check.py",
        c.check(s.path("grade"), pin),
    )
    d = s.read("grade", pin)
    replies = s.read("emit", d["emit"])
    _, last, _, _ = emit.earlier()
    training = prior.read("course", last["course"])
    rosters = grade.rosters(replies)
    ids, questions = panel.previous()
    assert all(
        x["id"] not in ids and check.spell(x["text"]) not in questions
        for x in rosters["fresh"]
    )
    refs = {k: check.independent(rows, training) for k, rows in rosters.items()}
    rng = np.random.Generator(np.random.PCG64(30270605))
    weights = np.stack(
        [np.bincount(x, minlength=256) for x in rng.choice(256, size=(10000, 256))]
    )
    ledger = {
        (x["cohort"], x["key"], x["model"], x["view"]): x
        for x in s.rows(replies, emit.REPLIES)
    }
    assert len(ledger) == 12288
    # Equality of complete readings can be rederived from the missing-mark counts.
    # Only replacements are allowed and the earlier replay checked the normalized runs.
    equal = changed = 0
    for (cohort, k, arm, v), r in ledger.items():
        if arm not in ("original", "output"):
            continue
        partner = ledger[cohort, k, "input" if arm == "original" else "both", v]
        if r["status"] != "ready" or r["blocked"] != partner["blocked"]:
            continue
        a = r["answers"]["ask"]
        z = partner["answers"]["ask"]

        def trace(d):
            return (
                d["output"],
                d["text"],
                d["actions"],
                d["stop"],
                [q[0] for q in d["trace"]],
            )

        equal += 1
        changed += int(trace(a) != trace(z))
    assert (changed == 0) == d["isolated"]
    scores = {k: {} for k in rosters}
    lookup = {(k, r["key"]): r for k, rows in rosters.items() for r in rows}
    for r in s.rows(d, grade.LEDGER):
        cohort, k, arm, v = r["cohort"], r["key"], r["arm"], r["view"]
        question = lookup[cohort, k]
        row = ledger.pop((cohort, k, arm, v))
        ans = row["answers"].get("ask")
        stop = bool(ans and ans["stop"] == "eos")
        g, lang = question["group"], question["language"]
        whole, occ, f1 = check.recount(
            ans["text"] if ans else "", stop, refs[cohort][question["id"], lang]
        )
        assert (r["group"], r["lang"], r["whole"], r["occurrence"], r["eos"]) == (
            g,
            lang,
            whole,
            occ,
            stop,
        )
        assert abs(f1 - r["f1"]) < 1e-10
        scores[cohort][g, lang, v, arm] = (whole, occ, int(stop), f1)
    assert not ledger
    maxdiff = 0.0
    for cohort, values in scores.items():
        result = d["groups"][cohort]
        flag, diff = intervals(values, result["sections"], weights)
        assert flag == result["criteria"] and len(values) == 6144
        maxdiff = max(diff, maxdiff)
    assert d["eligible"] == bool(d["groups"]["fresh"]["criteria"] and changed == 0)
    s.finish(
        "check",
        t,
        b,
        grade=pin,
        eligible=d["eligible"],
        error=maxdiff,
        answers=12288,
        comparisons=72,
        same_input=equal,
        changed=changed,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
