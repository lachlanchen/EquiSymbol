"""Reconstruct the factorial and region decisions from independent answer addresses."""

from collections import Counter
from itertools import zip_longest
import sys
import numpy as np
from research.follow_ink import confirm
from .study import E, R, ARMS, CONDITIONS, c, start, read, seal, quote
from . import verify


def intervals(values, js):
    draws = values[js].sum(1) / len(values)
    a, b = np.quantile(draws, [0.025, 0.975])
    return float(values.mean()), float(a), float(b)


def check_visual(ledger):
    r = list(c.consume(quote.E / "further.jsonl.gz", ledger["rows"]))
    flags = {}
    for item in r:
        group = {}
        for name, method in item["methods"].items():
            ok = all(
                x["area"] <= 2 * x["covered"] and x["covered"] > x["partner"]
                for x in method["questions"]
            )
            if len(method["questions"]) != 2 or ok != method["ok"]:
                raise ValueError("Incorrect page grade")
            group[name] = int(ok)
        key = item["view"], item["lang"], item["key"]
        assert key not in flags
        flags[key] = group
    assert ledger["decision"]["selected"] == "place"
    gen = np.random.default_rng(1200397)
    for n in (128, 82, 64, 64):
        gen.integers(n, size=(10000, n))
    checks = 0
    for lang, n in (("en", 86), ("es", 6), ("de", 9)):
        js = gen.integers(n, size=(10000, n))
        for view in ("photo", "typed"):
            a = ledger["by_language"][lang][view]
            points = {
                k: np.array(
                    [v[k] for (x, y, _), v in flags.items() if x == view and y == lang]
                )
                for k in ledger["methods"]
            }
            for name, col in points.items():
                assert col.shape == (n,) and col.sum() == a["methods"][name]["success"]
                for rival in [None] + [k for k in points if k != name]:
                    diff = col if rival is None else col - points[rival]
                    z = a["paired"][name]
                    ref = z["success"] if rival is None else z["minus"][rival]
                    np.testing.assert_allclose(
                        intervals(diff, js),
                        [ref["point"], ref["low"], ref["high"]],
                        rtol=0,
                        atol=1e-12,
                    )
                    checks += 1
    return flags, checks


def rows(meta, source, answers, output, new, flags):
    expected = {r["key"]: r for r in source["cases"]}
    assert len(expected) == 101
    raw = {}
    for r in verify.records(output):
        k = (r["key"], r["arm"], r["view"], r["id"])
        assert k not in raw
        raw[k] = r
    assert len(raw) == 1616
    counts = Counter()
    for addr, line in zip_longest(
        source["cases"], c.consume(E / "rows.jsonl.gz", meta["rows"])
    ):
        key = addr["key"]
        lang = addr["lang"]
        assert line["key"] == key and key in expected and addr == expected.pop(key)
        assert line["region_pair"] == flags["photo", lang, key]["place"]
        correct = {}
        for a in ARMS:
            test = []
            for v in CONDITIONS:
                hit = 0
                for i, s in enumerate(addr["ids"]):
                    r = raw.pop((key, a, v, s))
                    assert r["lang"] == lang
                    ref = answers[lang, addr["page"], s]
                    outcome = confirm.derive(r["record"], ref)
                    target = line["conditions"][a][v][i]
                    assert (
                        outcome.items() <= target.items()
                        and target["packet"] == r["packet"]
                    )
                    text = r["record"]["text"]
                    support = outcome["valid"] and confirm.norm(ref) in confirm.norm(
                        text
                    )
                    assert support == target["contains"]
                    for k, b in dict(**outcome, contains=support).items():
                        counts[lang, a, v, k] += int(b)
                    hit += int(outcome["exact"])
                test.append(hit)
            correct[a] = int(test == [2, 0])
        assert line["joint"] == (correct["write"] and line["region_pair"])
        new[lang].append((correct, int(line["region_pair"])))
    assert not raw and not expected
    return counts


def run(pin):
    tick = start("verification")
    result = read("result", pin)
    frozen = read("freeze", result["closure"])
    output = read("emit", frozen["emit"])
    region = quote.receipt("further", result["quoted"])
    archive = quote.receipt("closure", region["closure"])
    assert frozen["closure"] == region["closure"] == output["closure"]
    train = quote.receipt("fit", quote.receipt("read", archive["read"])["fit"])
    source = quote.receipt("sources", train["sources"])
    answers = confirm.originals(
        dict(exams=source["cases"], originals={"MLQA_V1.zip": source["zip"]})
    )
    flags, tests = check_visual(region)
    new = {k: [] for k in ("en", "es", "de")}
    counts = rows(result, source, answers, output, new, flags)
    rng = np.random.default_rng(1200398)
    details = {}
    for lang, items in new.items():
        scores = np.array(
            [
                [x[k] for k in ("write_short", "base_short", "write", "base")] + [b]
                for x, b in items
            ]
        )
        adapted, shortened, write, base, quote_hit = scores.T
        truth = result["by_language"][lang]
        assert int(write @ quote_hit) == truth["joint"]
        assert len(items) == truth["n"] and quote_hit.sum() == truth["quotation"]
        js = rng.integers(len(items), size=(10000, len(items)))
        diff = dict(
            matched_short=adapted - shortened,
            matched_original=write - base,
            ordinary_against_instruction=write - shortened,
            instruction_in_writer=adapted - write,
            instruction_in_base=shortened - base,
            interaction=adapted - write - shortened + base,
        )
        for d, x in diff.items():
            ref = truth["contrasts"][d]
            np.testing.assert_allclose(
                intervals(x, js), [ref["delta"], *ref["interval"]], rtol=0, atol=1e-12
            )
            assert {str(k): v for k, v in Counter(x).items()} == ref["histogram"]
        for a in ARMS:
            for mode in CONDITIONS:
                for k in ("contains", "valid", "literal", "exact"):
                    assert counts[lang, a, mode, k] == truth["arms"][a][mode][k]
        details[lang] = dict(
            answers_and_quote=int(write @ quote_hit),
            answers_only=int(write @ (1 - quote_hit)),
            quote_only=int((1 - write) @ quote_hit),
            neither=int((1 - write) @ (1 - quote_hit)),
        )
    seal(
        "verification",
        tick,
        dict(
            result=pin,
            archive=source["zip"],
            questions=len(answers),
            replies=1616,
            visual_intervals=tests,
            answer_intervals=18,
            intersection=details,
        ),
        [
            R / "recount.py",
            R / "verify.py",
            E / "result.json",
            quote.previous.R / "confirm.py",
        ],
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
