"""Supply the score key only after physical and paired replay."""

import sys
import numpy as np
from research.question_alphabet import grade as methods
from research.direct_questions import grade as reference
from equisymbol.direct_questions.forms import VIEWS
from . import study as s, emit, reopen, panel
from .study import c

CODE = [*reopen.CODE, *methods.CODE, s.R / "grade.py"]
LEDGER = "pairs.gz"


def ledger(observations, roster, tapes):
    bank = reference.join(roster, panel.first.records())
    support, tally = methods.surfaces(roster, *tapes)
    source = {r["key"]: r for r in roster}
    out = []
    baseline = {}
    for row in observations:
        key, arm, view = row["key"], row["model"], row["view"]
        meta = source[key]
        lang, g = meta["language"], meta["group"]
        d = row["answers"].get("ask")
        text = d["text"] if d else ""
        eos = d is not None and d["stop"] == "eos"
        act = d["actions"] if d else []
        extra = [x for x in act if x >= len(tapes[0].ink.names)]
        if arm == "original":
            baseline[key, view] = (row.get("blocked", 0), d)
        gap, control = baseline[key, view]
        unchanged = reopen.earlier.same(control, d)
        assert row.get("blocked", 0) <= gap and arm in emit.previous.ARMS
        out.append(
            dict(
                key=key,
                lang=lang,
                group=g,
                view=view,
                arm=arm,
                missing=int(d is None),
                eos=int(eos),
                empty=int(not text),
                extra=extra,
                changed=int(not all(unchanged[:2])),
                old=gap,
                blocked=row.get("blocked", 0),
                spell=support[meta["id"], lang],
                **reference.method.match(text, eos, bank[g, lang]),
            )
        )
    return out, tally


def rosters(doc):
    original = emit.prior.read("panel", s.OLD)
    fresh = s.read("panel", doc["panel"])
    return dict(
        repeated=list(emit.prior.rows(original, panel.QUESTIONS)),
        fresh=list(s.rows(fresh, panel.QUESTIONS)),
    )


def gate(sections):
    primary = [sections["zh_tw"][v]["paired"]["both-original"] for v in VIEWS]
    return all(d["low"] > 0 for d in primary) and all(
        sections[k][v]["paired"]["both-original"]["difference"] >= -0.05
        for v in VIEWS
        for k in s.LANGS
        if k != "zh_tw"
    )


def main(pin):
    t, b = s.begin("grade", *CODE, c.check(s.path("reopen"), pin))
    verified = s.read("reopen", pin)
    doc = s.read("emit", verified["emit"])
    index = np.random.default_rng(s.SEED).integers(0, s.GROUPS, size=(10000, s.GROUPS))
    records = rosters(doc)
    tapes = emit.previous.tapes()
    all_ = list(s.rows(doc, emit.REPLIES))
    groups = {}
    scores = []
    for key, roster in records.items():
        rows, spelling = ledger([v for v in all_ if v["cohort"] == key], roster, tapes)
        assert len(rows) == 8 * s.COUNT
        scores.extend(dict(r, cohort=key) for r in rows)
        sections = {
            lang: {
                v: methods.stats(
                    [r for r in rows if r["lang"] == lang and r["view"] == v], index
                )
                for v in VIEWS
            }
            for lang in s.LANGS
        }
        groups[key] = dict(
            sections=sections, spelling=spelling, criteria=gate(sections)
        )
        print(
            key,
            [sections["zh_tw"][v]["paired"]["both-original"] for v in VIEWS],
            flush=True,
        )
    assert len(scores) == len(all_) == 12288
    s.finish(
        "grade",
        t,
        b,
        reopen=pin,
        emit=verified["emit"],
        files={LEDGER: c.rows(s.W / LEDGER, scores)},
        isolated=verified["isolated"],
        eligible=verified["isolated"] and groups["fresh"]["criteria"],
        groups=groups,
        seed=s.SEED,
        draws=10000,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
