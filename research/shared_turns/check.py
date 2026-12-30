"""Recount persisted predictions, all eligibility tests and all intervals."""

from collections import Counter, defaultdict
from statistics import fmean
import sys
from unicodedata import normalize
import numpy as np

from research.turn_memory import check as vote
from . import study as s, grade as g, seal
from .study import c


def compare(x, y):
    if x == y:
        return 0.0
    assert x is not None and y is not None and abs(x - y) < 3e-12, (x, y)
    return abs(x - y)


def fresh(qa, locale, usable, reject, text):
    strings = [z["text"].strip() for z in qa.get("answers", []) if z["text"].strip()]

    def encode(x):
        if locale == "en":
            return vote.tokens(x)
        return tuple(ch for ch in normalize("NFKC", x).casefold() if ch.isalnum())

    if locale == "en":
        flags = [z == "CANNOTANSWER" for z in strings]
        refusal = None if not flags else sum(flags) > len(flags) - sum(flags)
        refs = [v for v, skip in zip(strings, flags) if not skip]
    else:
        refusal = str(qa["is_impossible"]).casefold() == "true"
        refs = strings
    missing = refusal is None or (not refusal and not any(map(encode, refs)))
    exact = f1 = 0.0
    if usable and not missing:
        if refusal:
            exact = f1 = float(reject)
        elif not reject:
            asked = encode(text)
            for ans in map(encode, refs):
                if not ans or not asked:
                    continue
                count = sum(min(ans.count(x), n) for x, n in Counter(asked).items())
                f1 = max(f1, 2 * count / (len(ans) + len(asked)))
                exact = max(exact, float(ans == asked))
    return refusal, missing, exact, f1


def verify(result):
    release = s.read("seal", result["seal"])
    assert release["verified"]
    runs = seal.runs(release["runs"])
    pages = s.read("roster", runs["joint"]["roster"])
    sources = list(s.rows(pages, "requests.gz"))
    labels = {}
    for language in ("en", "zh"):
        pool = list(g.src.q.source(language, False))
        taken = {tuple(z["index"]): z for z in sources if z["lang"] == language}
        for record in pool:
            z = taken.get(tuple(record["index"]))
            if z:
                assert (
                    z["passage"] == record["passage"]
                    and z["article"] == record["article"]
                )
                for j, (query, item) in enumerate(
                    zip(z["questions"], record["qas"], strict=True)
                ):
                    assert query == g.src.q.horizontal(item["question"])
                    labels[z["i"], j] = item
    assert len(labels) == pages["turns"]
    lines = c.read(vote.census.DEV, vote.census.d.DEV)["data"]
    records = list(s.rows(result, g.TABLE))
    assert len(records) == result["n"]
    ledger = {(a["panel"], a["label"], a["i"], a["turn"]): a for a in records}
    assert len(ledger) == len(records)
    peak = 0.0
    n = 0
    for k, d in runs.items():
        for mode in d["profile"]:
            count = 0
            for r in seal.rows(d, mode):
                i, j = r["i"], r["turn"]
                locale = r["scope"]
                text = r.get("text") or ""
                ok = not r["failure"] and bool(text.strip())
                if mode in ("coqa", "archive"):
                    line = lines[i]
                    refs = [
                        a[j]["input_text"]
                        for a in [line["answers"], *line["additional_answers"].values()]
                    ]
                    em, f1 = vote.scores(refs, text) if ok else (0.0, 0.0)
                    mark = ledger.pop((mode, k, i, j))
                    assert (
                        mark["domain"] == line["source"] == locale
                        and mark["group"] == i
                    )
                else:
                    tag = k if mode == "clean" else k + "_" + mode
                    mark = ledger.pop((locale, tag, i, j))
                    assert (
                        mark["group"] == sources[i]["group"]
                        and sources[i]["lang"] == locale
                    )
                    negative, miss, em, f1 = fresh(
                        labels[i, j], locale, ok, bool(r.get("reject")), text
                    )
                    assert negative == mark["negative"] and miss == mark["missing"]
                    assert mark["reject"] == (ok and r["reject"])
                assert ok == mark["usable"]
                peak = max(peak, compare(mark["em"], em), compare(mark["f1"], f1))
                n += 1
                count += 1
            assert count == release["audit"][k][mode]["turns"]
    assert n == release["requests"]
    # Reused grades are tied to both independent audits and their source ledger.
    small = g.tm.s.read("result", g.tm.s.read("check", result["native"])["result"])
    larger = g.t.read("result", g.t.read("check", result["companion"])["result"])
    for r in g.tm.s.rows(small, g.tm.TABLE):
        if r["arm"] == "words" and r["mode"] in ("clean", "archive"):
            rec = ledger.pop(
                (
                    "coqa" if r["mode"] == "clean" else "archive",
                    "words",
                    r["index"],
                    r["turn"],
                )
            )
            assert (
                r["valid"] == rec["usable"]
                and rec["group"] == r["index"]
                and rec["domain"] == r["domain"]
            )
            peak = max(peak, compare(r["em"], rec["em"]), compare(r["f1"], rec["f1"]))
    panel = g.t.panel()[0]
    ids = {g.tm.d.d.address(r["id"]): j for j, r in enumerate(lines)}
    for row in g.t.rows(larger, "grades.gz"):
        if row["mode"] == "intact":
            i = ids[panel[row["i"]]["id"]]
            rec = ledger.pop(("archive", "companion", i, row["turn"]))
            assert rec["domain"] == row["domain"] and rec["group"] == i
            assert all(rec[x] == row[x] for x in ("em", "f1", "usable"))
    assert not ledger
    return records, peak


def compare_slice(m, rows):
    if not rows:
        assert m is None
        return 0.0
    assert len(rows) == m["n"] and len({r["group"] for r in rows}) == m["groups"]
    assert len({r["i"] for r in rows}) == m["pages"]
    assert sum(r["usable"] for r in rows) == m["usable"]
    peak = max(compare(m[k], fmean(r[k] for r in rows)) for k in ("f1", "em"))
    if "negative" in rows[0]:
        actual = sum(v["negative"] is True for v in rows)
        pos = [r for r in rows if r["negative"] is False]
        got = sum(v["reject"] for v in rows)
        right = sum(v["negative"] is True and v["reject"] for v in rows)
        assert (actual, len(pos), got, right) == tuple(
            m[k] for k in ("negatives", "answers", "declined", "right_declines")
        )
        assert sum(r["missing"] for r in rows) == m["missing"]
        compare(right / actual if actual else None, m["recall"])
        compare(right / got if got else None, m["precision"])
        for score in ("f1", "em"):
            compare(
                fmean(r[score] for r in pos) if pos else None, m["positive_" + score]
            )
    return peak


def cluster(table):
    grid = []
    seen = set()
    for (i, j), row in sorted(table.items()):
        if row["group"] not in seen:
            seen.add(row["group"])
            grid.append(row)
    rng = np.random.default_rng(30270103)
    order = {z["group"]: a for a, z in enumerate(grid)}
    if "domain" in grid[0]:
        idx = np.hstack(
            [
                rng.choice(
                    [i for i, z in enumerate(grid) if z["domain"] == k],
                    (10000, sum(z["domain"] == k for z in grid)),
                )
                for k in g.tm.GROUPS
            ]
        )
    else:
        idx = rng.choice(np.arange(len(grid)), (10000, len(grid)))
    return order, idx


def interval(table, ref, order, idx, later, bounds):
    cnt = np.zeros(len(order), dtype="i8")
    delta = np.zeros(len(order), dtype="f8")
    assert set(table) == set(ref)
    positive = negative = 0
    for key, z in sorted(table.items()):
        if later and key[1] == 0:
            continue
        i = order[z["group"]]
        v = z["f1"] - ref[key]["f1"]
        delta[i] += v
        cnt[i] += 1
        positive += int(v > 0)
        negative += int(v < 0)
    if not cnt.sum():
        assert bounds is None
        return 0.0
    assert cnt.sum() == bounds["n"] and (cnt > 0).sum() == bounds["groups"]
    assert (positive, negative) == (bounds["more"], bounds["less"])
    denom = cnt[idx].sum(1)
    values = delta[idx].sum(1)[denom > 0] / denom[denom > 0]
    assert len(values) == bounds["draws"]
    ci = np.quantile(values, [0.025, 0.975])
    return max(
        compare(delta.sum() / cnt.sum(), bounds["delta"]),
        *(compare(a, b) for a, b in zip(ci, bounds["interval"], strict=True)),
    )


def confirm(data, score):
    errors = intervals = 0
    for panel in ("en", "zh", "coqa", "archive"):
        selectors = defaultdict(dict)
        for rec in data:
            if rec["panel"] == panel:
                selectors[rec["label"]][rec["i"], rec["turn"]] = rec
        assert set(selectors) == set(score["scores"][panel])
        for k, grp in selectors.items():
            names = score["scores"][panel][k]
            errors = max(errors, compare_slice(names["all"], list(grp.values())))
            for name in ("first", "later"):
                errors = max(
                    errors,
                    compare_slice(
                        names[name],
                        [
                            r
                            for (i, j), r in grp.items()
                            if bool(j) == (name == "later")
                        ],
                    ),
                )
            for name, marks in names.get("by_source", {}).items():
                errors = max(
                    errors,
                    compare_slice(
                        marks, [r for r in grp.values() if r["domain"] == name]
                    ),
                )
        schedule = cluster(selectors["shared"])
        for contrast, values in score["pairs"][panel].items():
            a, b = contrast.split("-")
            for cond, summary in values.items():
                errors = max(
                    errors,
                    interval(
                        selectors[a], selectors[b], *schedule, cond == "later", summary
                    ),
                )
                intervals += int(bool(summary))
    return errors, intervals


def rule(report):
    def stat(panel, k="shared"):
        return report["scores"][panel][k]["all"]

    def lower(panel, arm, base, later=False):
        item = report["pairs"][panel][arm + "-" + base]["later" if later else "all"]
        return item["interval"][0] if item else -1.0

    qualified = [
        k
        for k in ("en", "zh")
        if stat(k)["groups"] >= 32
        and stat(k)["answers"] >= 24
        and stat(k)["negatives"] >= 24
    ]
    decision = report["decision"]
    assert sorted(qualified) == sorted(k for k, v in decision["coverage"].items() if v)
    enough = len(qualified) == 2
    assert decision["advantage"] == (
        enough and all(lower(k, "shared", "tagged") > 0 for k in qualified)
    )
    admitted = []
    for arm in ("shared", "tagged"):
        passed = enough
        assert decision["history"][arm] == (
            "en" in qualified and lower("en", arm, arm + "_alone", True) > 0
        )
        for panel, floor in zip(("en", "zh", "coqa"), (0.4, 0.55, 0.4)):
            v = stat(panel, arm)
            ok = 100 * v["usable"] >= 95 * v["n"] and v["f1"] > floor
            ok &= lower(panel, arm, "words" if panel == "coqa" else "joint") > -0.03
            if panel != "coqa":
                ok &= (
                    5 * v["right_declines"] >= 2 * v["negatives"]
                    and lower(panel, arm, arm + "_substitute") > 0
                )
            passed &= ok
        assert passed == all(decision["eligible"][arm].values())
        if passed:
            admitted.append(arm)
    assert decision["application"] == (admitted[0] if admitted else None)
    return admitted


def main(pin):
    assert __debug__
    now, b = s.begin(
        "check",
        s.R / "check.py",
        s.R / "grade.py",
        vote.s.R / "check.py",
        s.path("result"),
    )
    report = s.read("result", pin)
    assert report["seed"] == 30270103 and report["draws"] == 10000
    data, peak = verify(report)
    error, count = confirm(data, report)
    names = rule(report)
    print(names, peak, error, count, flush=True)
    s.finish(
        "check",
        now,
        b,
        result=pin,
        verified=True,
        n=len(data),
        rows=peak,
        aggregates=error,
        intervals=count,
        admitted=names,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
