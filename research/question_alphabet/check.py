"""Rebuild the four-way comparisons separately, using group counts as weights."""

import sys
import numpy as np
from research.direct_questions import study as prior, check, panel
from . import study as s, emit, grade
from .study import c


def contrasts(a, i, o, b):
    return dict(
        zip(
            (
                "both-original",
                "input-original",
                "both-input",
                "both-output",
                "output-original",
                "interaction",
            ),
            (b - a, i - a, b - i, b - o, o - a, (b - o) - (i - a)),
            strict=True,
        )
    )


def main(pin):
    t, b = s.begin(
        "check",
        *grade.CODE,
        s.R / "check.py",
        prior.R / "check.py",
        c.check(s.path("grade"), pin),
    )
    doc = s.read("grade", pin)
    writer = s.read("emit", doc["emit"])
    _, last, _, _, base = emit.links(writer["prior"])
    roster = list(prior.rows(prior.read("panel", base["panel"]), panel.QUESTIONS))
    source = {r["key"]: r for r in roster}
    aliases = check.independent(roster, prior.read("course", last["course"]))
    keyed = {}
    for ans in s.rows(writer, emit.REPLIES):
        ident = (ans["key"], ans["model"], ans["view"])
        assert ident not in keyed
        keyed[ident] = ans["answers"].get("ask")
    hits = {}
    for row in s.rows(doc, grade.LEDGER):
        question = source[row["key"]]
        k, v, g, m = row["lang"], row["view"], row["group"], row["arm"]
        assert k == question["language"] and g == question["group"]
        a = keyed.pop((row["key"], m, v))
        ok = bool(a and a["stop"] == "eos")
        hit, occurrence, f = check.recount(
            a["text"] if a else "", ok, aliases[question["id"], k]
        )
        assert (
            ok == row["eos"]
            and hit == row["whole"]
            and occurrence == row["occurrence"]
            and abs(f - row["f1"]) < 1e-12
        )
        assert (
            [x for x in a["actions"] if x >= 8288] == row["extra"]
            if a
            else not row["extra"]
        )
        hits[k, v, g, m] = hit
    assert len(hits) == 6144 and not keyed
    assert doc["seed"] == 30270603 and doc["draws"] == 10000
    idx = np.random.default_rng(30270603).choice(256, size=(10000, 256), replace=True)
    w = np.array([np.bincount(q, minlength=256) for q in idx])
    drift = []
    ok = True
    for lang in ("zh_tw", "zh_cn", "en"):
        for v in ("picture", "typed"):
            outcome = doc["sections"][lang][v]
            arms = ("original", "input", "output", "both")
            matrix = []
            for m in arms:
                hits1 = np.array([hits[lang, v, g, m] for g in range(256)])
                assert sum(hits1) == outcome["summary"][m]["all"]["whole"]
                matrix.append(hits1)
            for name, x in contrasts(*matrix).items():
                lo, hi = np.percentile(w @ x / 256, [2.5, 97.5])
                count = int(sum(x))
                q = outcome["paired"][name]
                assert (
                    count == q["sum"]
                    and q["positive"] == sum(x > 0)
                    and q["negative"] == sum(x < 0)
                )
                drift.extend(
                    (
                        abs(lo - q["low"]),
                        abs(hi - q["high"]),
                        abs(count / 256 - q["difference"]),
                    )
                )
                if name == "both-original":
                    ok = bool(ok and (lo > 0 if lang == "zh_tw" else count >= -12))
    assert ok == doc["eligible"] and max(drift) < 1e-12 and len(drift) == 108
    s.finish(
        "check",
        t,
        b,
        grade=pin,
        eligible=ok,
        answers=len(hits),
        comparisons=len(drift) // 3,
        error=max(drift),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
