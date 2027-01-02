"""Matched comparisons of visible spelling support and independently graded answers."""

from collections import Counter
import sys
import numpy as np
from equisymbol.answer_runs.tape import BARRIER
from equisymbol.direct_questions.forms import VIEWS, tidy
from research.direct_questions import grade as reference, panel, study as prior
from . import study as s, emit, reopen
from .study import c

CODE = [*reopen.CODE, *reference.CODE, s.R / "grade.py"]
LEDGER = "judgments.gz"
DRAWS = 10000
COEFFICIENTS = {
    "both-original": (-1, 0, 0, 1),
    "input-original": (-1, 1, 0, 0),
    "both-input": (0, -1, 0, 1),
    "both-output": (0, 0, -1, 1),
    "output-original": (-1, 0, 1, 0),
    "interaction": (1, -1, -1, 1),
}


def spellable(tape, name):
    marks = tape.material(tidy(name))
    return (
        bool(marks)
        and BARRIER not in marks
        and all((v,) in tape.abc.indices for v in marks)
    )


def surfaces(roster, old, new):
    selected = {r["id"] for r in roster}
    tally = {k: Counter() for k in s.LANGS}
    support = {}
    for r in panel.first.records():
        if r["example_id"] not in selected:
            continue
        for lang in s.LANGS:
            k = (r["example_id"], lang)
            assert k not in support
            names = {
                tidy(value)
                for d in r["answers"].get(lang) or []
                for value in (d.get("text"), *(d.get("aliases") or []))
                if isinstance(value, str) and reference.method.tokenize(value)
            }
            a, b = ({v for v in names if spellable(t, v)} for t in (old, new))
            assert a <= b
            support[k] = (len(names), len(a), len(b))
            tally[lang].update(
                questions=1,
                with_alias=int(bool(names)),
                original=int(bool(a)),
                expanded=int(bool(b)),
                newly_possible=int(bool(b) and not a),
                strings=len(names),
                old=len(a),
                new=len(b),
            )
    assert len(support) == s.COUNT
    return support, tally


def ledger(doc, roster, tapes):
    bank = reference.join(roster, panel.first.records())
    support, tally = surfaces(roster, *tapes)
    source = {r["key"]: r for r in roster}
    out = []
    baseline = {}
    for row in s.rows(doc, emit.REPLIES):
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
        unchanged = reopen.same(control, d)
        assert row.get("blocked", 0) <= gap and arm in emit.ARMS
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


def subset(rows):
    x = Counter(v for r in rows for v in r["extra"])
    return dict(
        requests=len(rows),
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "whole",
                "occurrence",
                "eos",
                "missing",
                "empty",
                "changed",
                "blocked",
            )
        },
        f1=sum(r["f1"] for r in rows) / len(rows) if rows else None,
        extra=sum(x.values()),
        extra_types=len(x),
        extra_answers=sum(bool(r["extra"]) for r in rows),
        extra_exact=sum(int(bool(r["extra"])) * r["whole"] for r in rows),
        gap=sum(r["blocked"] > 0 for r in rows),
        restored=sum(r["old"] > 0 and r["blocked"] == 0 for r in rows),
    )


def stats(block, index):
    x = {}
    cols = []
    for arm in emit.ARMS:
        cells = sorted([r for r in block if r["arm"] == arm], key=lambda r: r["group"])
        assert [r["group"] for r in cells] == list(range(s.GROUPS))
        x[arm] = dict(
            all=subset(cells),
            gap=subset([r for r in cells if r["old"]]),
            intact=subset([r for r in cells if not r["old"]]),
        )
        cols.append([r["whole"] for r in cells])
    grid = np.array(cols, dtype=np.int32)
    pairs = {}
    for k, coef in COEFFICIENTS.items():
        delta = np.asarray(coef) @ grid
        low, high = np.quantile(delta[index].mean(axis=1), [0.025, 0.975])
        pairs[k] = dict(
            difference=float(delta.mean()),
            low=float(low),
            high=float(high),
            positive=int(sum(delta > 0)),
            negative=int(sum(delta < 0)),
            sum=int(sum(delta)),
        )
    return dict(summary=x, paired=pairs)


def main(pin):
    t, b = s.begin("grade", *CODE, c.check(s.path("reopen"), pin))
    verified = s.read("reopen", pin)
    doc = s.read("emit", verified["emit"])
    *_, census = emit.links(doc["prior"])
    questions = prior.read("panel", census["panel"])
    roster = list(prior.rows(questions, panel.QUESTIONS))
    rows, support = ledger(doc, roster, emit.tapes())
    assert len(rows) == doc["requests"] == 8 * s.COUNT
    index = np.random.Generator(np.random.PCG64(s.SEED)).integers(
        0, s.GROUPS, (DRAWS, s.GROUPS)
    )
    sections = {
        lang: {
            view: stats(
                [r for r in rows if r["lang"] == lang and r["view"] == view], index
            )
            for view in VIEWS
        }
        for lang in s.LANGS
    }
    primary = [sections["zh_tw"][v]["paired"]["both-original"] for v in VIEWS]
    passes = all(d["low"] > 0 for d in primary) and all(
        sections[k][v]["paired"]["both-original"]["difference"] >= -0.05
        for v in VIEWS
        for k in s.LANGS
        if k != "zh_tw"
    )
    print("primary", primary, "eligible", passes, flush=True)
    s.finish(
        "grade",
        t,
        b,
        files={LEDGER: c.rows(s.W / LEDGER, rows)},
        reopen=pin,
        emit=verified["emit"],
        sections=sections,
        spelling=support,
        eligible=passes,
        seed=s.SEED,
        draws=DRAWS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
