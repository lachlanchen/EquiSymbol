"""Verify all development and test streams before comparing column subjects."""

import hashlib
import math
import argparse
import time
import os
from scipy.stats import binomtest
from research.train_stream_column import (
    ARM_NAMES,
    GUESSES,
    ALPHABET,
    OUT,
    HIDDEN,
    FREEZE,
    read,
    write,
    SUBJECTS,
    sha,
    selected,
    references,
    validated_fit,
)

RESULT = OUT / "result.json"
LEDGER = HIDDEN / "readings.json"


def recount(pin):
    if not pin or sha(FREEZE) != pin:
        raise ValueError("Unverified optical outputs")
    seal = read(FREEZE)
    fit = validated_fit(seal["fit"])
    if (
        sha(GUESSES) != seal["answers"]
        or sha(ALPHABET) != seal["alphabets"]
        or seal["arms"] != list(ARM_NAMES)
    ):
        raise ValueError("Earlier answers modified")
    alph = read(ALPHABET)
    rows = read(GUESSES)
    assert list(rows) == ["dev", "test"]
    for part in rows:
        originals = selected(part)
        for src, q in zip(originals, rows[part], strict=True):
            assert src["png"] == q["png"] and src["id"] == q["id"] and list(q["arms"]) == list(ARM_NAMES)
            for name, guesses in q["arms"].items():
                require = q["crops"] > (3 if name == "early" else 0)
                assert len(guesses) == 5 * require
                assert len({z["spelling"] for z in guesses}) == len(guesses)
                assert all(
                    math.isfinite(z["mass"]) and 0 <= z["mass"] <= 1 and len(z["spelling"]) == 1
                    for z in guesses
                )
                assert guesses == sorted(guesses, key=lambda z: (-z["mass"], z["spelling"]))
    union = set(alph["sign"]) | set(alph["ctc"])
    for a, letters in (("line", alph["ctc"]), ("sign", alph["sign"]), ("union", sorted(union))):
        assert fit["basis"][a] == hashlib.sha256("".join(letters).encode()).hexdigest()
    return fit, rows, {k: set(v) for k, v in alph.items()} | {"union": union}


def exact(gains, losses, n):
    def bounds(count):
        return binomtest(count, n).proportion_ci(0.975)

    a, b = bounds(gains), bounds(losses)
    return dict(
        gains=gains,
        losses=losses,
        delta=(gains - losses) / n,
        limits=[a.low - b.high, a.high - b.low],
        sign_p=float(binomtest(gains, gains + losses).pvalue) if gains + losses else 1.0,
    )


def hits(guesses, ref):
    names = [z["spelling"] for z in guesses]
    return dict(
        exact=int(bool(names) and names[0] == ref[:1]),
        hit=int(bool(names) and names[0] in ref),
        first_five=int(bool(set(names) & set(ref))),
        empty=int(not names),
    )


def assess(part, rows, letters, baseline):
    src = selected(part)
    refs = references(part, SUBJECTS)
    assert len(rows) == len(src) == len(refs)
    books = [x["book"] for x in src]
    readings = []
    for i, (s, answers, ref) in enumerate(zip(src, rows, refs, strict=True)):
        same = [j for j, b in enumerate(books) if b == s["book"]]
        j = same[(same.index(i) + 1) % len(same)]
        assert i != j
        allarms = {**answers["arms"], "exchange": rows[j]["arms"]["all"]}
        readings.append(
            dict(
                id=s["id"],
                reference=ref,
                donor=rows[j]["id"],
                book=s["book"],
                out=allarms,
                hits={k: hits(v, ref) for k, v in allarms.items()},
                represented={k: int(bool(set(ref) & a)) for k, a in letters.items()},
            )
        )

    def summary(records):
        arms = records[0]["hits"]

        def total(s):
            return {key: sum(x[key] for x in s) for key in s[0]}

        totals = {k: total([r["hits"][k] for r in records]) for k in arms}
        compare = {}
        for name in arms:
            if name == "all":
                continue
            d = [r["hits"]["all"]["hit"] - r["hits"][name]["hit"] for r in records]
            compare[name] = exact(d.count(1), d.count(-1), len(records))
        missing = [r["id"] for r in records if not r["hits"]["all"]["hit"]]
        return dict(
            pages=len(records),
            first_miss=missing[0] if missing else None,
            represented=total([r["represented"] for r in records]),
            scores=totals,
            differences=compare,
        )

    whole = summary(readings)
    whole["books"] = {
        book: summary([r for r in readings if r["book"] == book]) for book in sorted(set(books))
    }
    h = whole["scores"]["all"]["hit"]
    whole["gate"] = dict(
        level=h >= 0.75 * len(rows),
        exchange=h > whole["scores"]["exchange"]["hit"],
        last=h >= whole["scores"][baseline]["hit"] - 1,
    )
    return whole, readings


def main(pin):
    if RESULT.exists() or LEDGER.exists():
        raise FileExistsError("Preserve existing readings and scores")
    start = time.perf_counter()
    fit, rows, letters = recount(pin)
    base = fit["comparator"]
    scores = {}
    ledger = {}
    for part in rows:
        scores[part], ledger[part] = assess(part, rows[part], letters, base)
        print(part, {k: v["hit"] for k, v in scores[part]["scores"].items()})
    for arm, key in [("all", "selection"), ("last", "dev_last"), ("last_ctc", "dev_last_ctc")]:
        if scores["dev"]["scores"][arm]["hit"] != fit[key]:
            raise ValueError("Development score changed")
    assert fit == recount(pin)[0]
    write(LEDGER, ledger)
    passed = all(all(r["gate"].values()) for r in scores.values())
    result = dict(
        code=sha(__file__),
        freeze=pin,
        references=SUBJECTS,
        comparator=base,
        ledger=sha(LEDGER),
        scores=scores,
        suggest=passed,
        benefit=scores["test"]["differences"][base]["limits"][0] > 0,
        run=os.getenv("INVOCATION_ID"),
        wall=time.perf_counter() - start,
    )
    write(RESULT, result)
    print("graded", sha(RESULT), base, passed, result["benefit"], scores["test"]["differences"][base])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("release")
    main(parser.parse_args().release)
