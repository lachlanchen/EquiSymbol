"""Independently read every prediction through its saved marks before scoring."""

from collections import Counter
import sys
from zipfile import ZipFile
from equisymbol.direct_questions.forms import Form
from equisymbol.answer_runs.tape import BARRIER
from . import study as s, course, emit, observe, panel
from .study import c


from research.written_numbers.reopen import recover, inspect


def main(pin):
    t, b = s.begin(
        "reopen",
        *emit.CODE,
        "research/written_numbers/reopen.py",
        s.R / "reopen.py",
        c.check(s.path("emit"), pin),
    )
    doc = s.read("emit", pin)
    picture = s.read("observe", doc["observe"])
    assert picture["panel"] == doc["panel"]
    data = s.read("panel", doc["panel"])
    tape = course.previous.tapes()
    roster = list(s.rows(data, panel.QUESTIONS))
    fields = list(s.rows(picture, observe.OBSERVED))
    assert len(fields) == len(roster) == s.COUNT
    marks = {}
    for q in roster:
        assert q["source"] == c.digest(q["text"])
    total = Counter()
    with ZipFile(s.file(data, panel.PIXELS)) as photos, ZipFile(
        s.file(picture, observe.SHOTS)
    ) as ink:
        for req, d in zip(roster, fields, strict=True):
            total["crops"] += inspect(tape, req, d, photos, ink)
            for view, k in (("typed", "typed"), ("picture", "view")):
                key = d[k]
                if key and key not in marks:
                    marks[key] = tape.observed(panel.contents(ink, key, "eqr"))
                    total["input_fields"] += 1
            total["source_questions"] += 1
        assert set(ink.namelist()) == {key + ".eqr" for key in marks}
        assert len(ink.namelist()) == len(marks) == picture["members"]
    seen = set()
    logs = iter(s.rows(doc, emit.REPLIES))
    checks = {}
    rules = {m: Form(tape, m) for m in ("ask",)}
    with ZipFile(s.file(doc, emit.INK)) as z:

        def read(key):
            seen.add(key + ".eqr")
            return panel.contents(z, key, "eqr")

        for stage in ("frozen", "trained"):
            ctr = checks[stage] = {mode: Counter() for mode in rules}
            for item in fields:
                for view, key in (("typed", item["typed"]), ("picture", item["view"])):
                    row = next(logs)
                    assert (
                        row["key"] == item["key"]
                        and row["model"] == stage
                        and row["view"] == view
                        and row["packet"] == key
                    )
                    if not key or not marks[key]:
                        assert not row["answers"] and row["status"] == (
                            "blank" if key else item["status"]
                        )
                        total["missing"] += 1
                        continue
                    assert row["marks"] == len(marks[key]) and row["blocked"] == marks[
                        key
                    ].count(BARRIER)
                    plans = {k: rule.plan(marks[key]) for k, rule in rules.items()}
                    assert row["lengths"] == {k: len(p.line) for k, p in plans.items()}
                    if not all(p.within for p in plans.values()):
                        assert not row["answers"] and row["status"] == "width"
                        total["missing"] += 1
                        continue
                    assert row["status"] == "ready" and set(row["answers"]) == set(
                        plans
                    )
                    for mode, out in row["answers"].items():
                        recover(tape, out, read)
                        log = ctr[mode]
                        log.update(
                            input=len(plans[mode].line),
                            issued=1,
                            empty=int(out["output"] is None),
                            decisions=len(out["trace"]),
                            marks=len(out["actions"]),
                        )
                        log[out["stop"]] += 1
                        total["reopened"] += 1
                        total["decisions"] += len(out["trace"])
                        total["returned"] += len(out["actions"])
            for m in rules:
                assert dict(ctr[m]) == doc["modes"][stage][m]["counts"]
            print(stage, total, flush=True)
        assert set(z.namelist()) == seen and len(z.namelist()) == doc["members"] == len(
            seen
        )
        assert next(logs, None) is None
    assert (
        total["reopened"] == doc["trials"]
        and total["reopened"] + total["missing"] == doc["requested"] == 4 * s.COUNT
    )
    s.finish(
        "reopen",
        t,
        b,
        emit=pin,
        modes=checks,
        counts=total,
        panel=doc["panel"],
        observe=doc["observe"],
        complete=total["missing"] == 0,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
