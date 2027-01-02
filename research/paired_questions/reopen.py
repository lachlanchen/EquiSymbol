"""Check the paired row experiment, including each image address and writing decision."""

from collections import Counter
import sys
from zipfile import ZipFile
from research.question_alphabet import reopen as earlier
from research.written_numbers.reopen import recover, inspect
from . import study as s, emit, observe, panel
from .study import c

CODE = [*emit.CODE, *earlier.CODE, s.R / "reopen.py"]


def transitions(counters, bucket, ans, x):
    ok = earlier.same(ans, x)
    counters[bucket].update(
        n=1, changed=int(not all(ok[:2])), paths=int(not ok[2]), scores=int(not ok[3])
    )


def main(pin):
    t, b = s.begin("reopen", *CODE, c.check(s.path("emit"), pin))
    doc = s.read("emit", pin)
    old, new = emit.previous.tapes()
    base, _, _, cam = emit.earlier()
    existing = {
        (r["model"], r["key"], r["view"]): r["answers"].get("ask")
        for r in emit.old.rows(base, emit.previous.REPLIES)
    }
    ledger = iter(s.rows(doc, emit.REPLIES))
    seen = set()
    results = {}
    variable = {
        arm: {k: Counter() for k in ("same", "different")} for arm in emit.previous.ARMS
    }
    with ZipFile(s.file(doc, emit.INK)) as z:

        def read(key):
            seen.add(key + ".eqr")
            return panel.contents(z, key, "eqr")

        for cohort in emit.COHORT:
            store, data = (
                (emit.prior, cam)
                if cohort == "repeated"
                else (s, s.read("observe", doc["observe"]))
            )
            new_data = store.read("panel", data["panel"])
            stats = Counter()
            with ZipFile(store.file(data, observe.SHOTS)) as ink, ZipFile(
                store.file(new_data, panel.PIXELS)
            ) as photos:
                for item, f in zip(
                    store.rows(new_data, panel.QUESTIONS),
                    store.rows(data, observe.OBSERVED),
                    strict=True,
                ):
                    stats["crops"] += inspect(old, item, f, photos, ink)
            variants, prompts, groups, width = emit.describe(store, data, old, new)
            buckets = {}
            for g in groups:
                left, right = (
                    max(len(prompts[i]["ask"].line) for i in g[j::2]) for j in (0, 1)
                )
                for idx in g:
                    buckets[idx] = "same" if left == right else "different"
            assert dict(width) == doc["issued"][cohort]["old_width"]
            ct = {
                arm: {k: Counter() for k in ("same", "different")}
                for arm in ("original", "output")
            }
            for a1, a2 in emit.PAIRS:
                for i in range(2 * s.COUNT):
                    answers = []
                    for j, arm in enumerate((a1, a2)):
                        row = next(ledger)
                        item, form = variants[j][i]
                        assert all(row[k] == v for k, v in item.items())
                        assert row["model"] == arm and row["cohort"] == cohort
                        assert row["answers"].keys() == form.keys()
                        d = row["answers"].get("ask")
                        answers.append(d)
                        if d is not None:
                            recover(new if a1 == "output" else old, d, read)
                            stats.update(
                                verified=1,
                                marks=len(d["actions"]),
                                steps=len(d["trace"]),
                            )
                        else:
                            stats["missing"] += 1
                        if cohort == "repeated":
                            prev = existing.pop((arm, row["key"], row["view"]))
                            transitions(variable[arm], buckets[2 * i + j], prev, d)
                    if answers[0] is not None:
                        identical = (
                            prompts[2 * i]["ask"].line == prompts[2 * i + 1]["ask"].line
                        )
                        transitions(
                            ct[a1], "same" if identical else "different", *answers
                        )
            assert stats["verified"] == doc["issued"][cohort]["attempts"] * 2
            results[cohort] = dict(counts=stats, paired=ct)
    assert (
        not next(ledger, None)
        and not existing
        and len(seen) == len(z.namelist()) == doc["members"]
        and seen == set(z.namelist())
    )
    isolated = all(
        not r["same"]["changed"] and not r["same"]["paths"]
        for q in results.values()
        for r in q["paired"].values()
    )
    s.finish(
        "reopen",
        t,
        b,
        emit=pin,
        results=results,
        previously=variable,
        isolated=isolated,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
