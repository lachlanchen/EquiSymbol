"""Full action-by-action check of page deletion on frozen document readings."""

from collections import Counter
from dataclasses import asdict
from statistics import median
from time import perf_counter_ns
import math
import sys

from equisymbol import page_effect as effect, sweep_attention as law
from research.reading_volume import study as old
from . import study as s

LIMIT = 1e-8
BANDS = ("one_to_four", "five_to_sixteen", "over_sixteen")


def strata(lang, pages):
    key = BANDS[(pages > 4) + (pages > 16)]
    return tuple((k, j) for k in ("both", lang) for j in ("all", key))


def panel(bindings, stats):
    for lang, pin in s.PAIR.items():
        key = "pair-" + lang
        doc = old.read(key, pin)
        bindings[str(old.path(key))] = pin
        for book in old.rows(doc, key + ".jsonl.gz"):
            pages = [p["index"] + 1 for p in book["pages"]]
            for q in book["records"]:
                if q["other"]:
                    continue
                for loc in strata(lang, len(pages)):
                    counts = stats[loc]
                    counts["enrolled"] += 1
                    counts["partial_document"] += int(bool(book["missing"]))
                if not q["report"].get("readings"):
                    continue
                sheets = [law.Sheet(**a) for a in q["report"]["readings"]]
                assert len(pages) == len(set(pages)) == len(sheets)
                baseline = law.choose(sheets, [a.size for a in sheets])
                saved = q["answers"]["uniform"]["decision"]
                assert asdict(baseline) | {"order": list(baseline.order)} == saved
                yield (
                    lang,
                    book["key"],
                    q["position"],
                    sheets,
                    pages,
                    effect.Answer.native(baseline),
                )


def check(question):
    lang, key, idx, sheets, pages, original = question
    fast = effect.remove(sheets, pages)
    reference = effect.separate(sheets, pages)
    assert len(fast) == len(pages)
    other = 0
    own = 0
    drift = Counter()
    counts = Counter(
        available=1,
        pages=len(pages),
        singleton=int(len(pages) == 1),
        inventory=int(original.word is not None),
    )
    normalizer = original.log_partition + math.log(sum(r.size for r in sheets))
    drift["partition"] = abs(
        original.bank_mass + math.fsum(r.quotation_mass for r in fast) - 1
    )
    for j, (action, ref) in enumerate(zip(fast, reference, strict=True)):
        assert action.page == ref.page == pages[j]
        p = math.exp(sheets[j].total + math.log(sheets[j].size) - normalizer)
        drift["quotation_mass"] = max(
            drift["quotation_mass"], abs(action.quotation_mass - p)
        )
        counts["fallback"] += int(action.fallback)
        a, b = action.result, ref.result
        if b is None:
            assert a is None and len(pages) == 1
            counts["empty"] += 1
            continue
        assert a is not None and a.identity == b.identity and a.field != j
        for attr in ("probability", "bank_mass", "log_partition"):
            drift[attr] = max(drift[attr], abs(getattr(a, attr) - getattr(b, attr)))
        changed = int(original.identity != a.identity)
        if original.word is not None:
            route = "inventory"
            other += changed
        elif j == original.field:
            route = "source"
            own += changed
            assert changed
        else:
            route = "other"
            # The surviving quotation keeps its score while all inventory
            # entries lose nonnegative votes. One common rescaling cancels.
            other += changed
            assert a.probability + LIMIT >= original.probability
        counts[route + "_changes"] += changed
        counts[route + "_tests"] += 1
    assert max(drift.values()) <= LIMIT and not counts["other_changes"]
    counts["inventory_sensitive"] += int(original.word is not None and other > 0)
    assert own == int(original.word is None and len(pages) > 1)
    # Additional structural check outside the timed loop, in probability
    # units with the ORIGINAL denominator. Only inventory decisions need
    # a bound on the number of changes.
    margin = None
    if original.word is not None:
        peaks = [math.exp(r.peak + math.log(r.size) - normalizer) for r in sheets]
        votes = [
            [math.exp(w + math.log(r.size) - normalizer) for w in r.words]
            for r in sheets
        ]
        words = [math.fsum(column) for column in zip(*votes, strict=True)]
        assert abs(words[original.word] - original.probability) < LIMIT
        runner = max(peaks + [p for i, p in enumerate(words) if i != original.word])
        margin = original.probability - runner
        assert margin >= -LIMIT
        eligible = 0
        for vote, removal in zip(votes, fast, strict=True):
            affordable = vote[original.word] + LIMIT >= margin
            if removal.result is not None:
                eligible += int(affordable)
                if removal.result.identity != original.identity:
                    assert affordable
        counts["inventory_eligible"] += eligible
        assert other * margin <= original.probability + LIMIT
    proof = dict(
        inventory_margin=margin,
        language=lang,
        key=key,
        index=idx,
        original=asdict(original),
        pages=pages,
        results=[asdict(a) for a in fast],
        counts=dict(counts),
        errors=dict(drift),
    )
    return proof


def clocks(items, stats):
    functions = [effect.separate, effect.remove]
    times = {k: {f.__name__: [] for f in functions} for k in stats}
    for repetition in range(5):
        totals = {f.__name__: Counter() for f in functions}
        for index, (lang, _, _, sheets, pages, _) in enumerate(items):
            order = -1 if (repetition + index) % 2 else 1
            for method in functions[::order]:
                tic = perf_counter_ns()
                result = method(sheets, pages)
                ns = perf_counter_ns() - tic
                assert len(result) == len(pages)
                del result
                for k in strata(lang, len(pages)):
                    totals[method.__name__][k] += ns
        for k in stats:
            for f in functions:
                times[k][f.__name__].append(totals[f.__name__][k])
    return times


def run(pin):
    assert pin == s.PLAN
    t, b = s.begin(
        "result",
        s.R / "benchmark.py",
        "research/formal/WithoutPage.lean",
        s.A / "kernel.json",
    )
    stats = {(a, j): Counter() for a in ("both", "en", "zh") for j in ("all", *BANDS)}
    items = list(panel(b, stats))
    assert (
        stats["en", "all"]["enrolled"] == 150 and stats["zh", "all"]["enrolled"] == 200
    )
    maxima = Counter()
    books = {k: set() for k in stats}
    rows = []
    # One complete warm-up of each method, with all fields checked.
    for sample in items:
        out = check(sample)
        maxima |= Counter(out["errors"])
        rows.append(out)
        for loc in strata(sample[0], len(sample[4])):
            books[loc].add((sample[0], sample[1]))
            stats[loc].update(out["counts"])
    times = clocks(items, stats)
    result = {key: {} for key in ("en", "zh", "both")}
    for k, r in stats.items():
        lang, group = k
        tested = r["available"]
        ref = median(times[k]["separate"])
        fast = median(times[k]["remove"])
        z = dict(
            statistics=dict(r),
            documents=len(books[k]),
            runs_ns=times[k],
            unavailable=r["enrolled"] - tested,
        )
        if tested:
            z.update(direct_s=ref * 1e-9, proposed_s=fast * 1e-9, ratio=ref / fast)
        result[lang][group] = z
    both = result["both"]["all"]
    assert len(rows) > 0
    name = "inspections.jsonl.gz"
    digest = s.c.rows(s.W / name, rows)
    s.finish(
        "result",
        t,
        b,
        files={name: digest},
        verified=True,
        results=result,
        max_error=dict(maxima),
        faster=both["ratio"] > 1,
        tolerance=LIMIT,
        alternating_passes=5,
        warmup_passes=1,
        timing_scope="All page deletions after the visual reading. No optical or neural calls.",
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
