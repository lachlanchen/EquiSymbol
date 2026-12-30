"""Compare the released ledgers to original sources and reconstruct the paired bootstrap."""

from collections import defaultdict
import sys
import numpy as np
from research.turn_memory import check as vote
from research.shared_turns import check as old
from research.shared_turns.check import compare, fresh, confirm
from . import study as s, grade as g, seal
from .study import c


def verify(result):
    release = s.read("seal", result["seal"])
    assert release["verified"]
    runs = seal.runs(release["runs"])
    pages = s.previous.read("roster", s.CENSUS)
    sources = list(s.previous.rows(pages, "requests.gz"))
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
    past = s.previous.read("result", result["old"])
    assert result["old"] == s.HISTORY
    frozen, drift = old.verify(past)
    for rec in frozen:
        assert ledger.pop((rec["panel"], rec["label"], rec["i"], rec["turn"])) == rec
    assert not ledger
    return records, max(peak, drift)


def combined(rows, report):
    assert report["combined_seed"] == 30270143
    generator = np.random.default_rng(30270143)
    methods = ["full", "warm", "branches"]
    overall = np.zeros((10000, 3))
    done = np.zeros(3)
    for p in ("en", "zh", "coqa"):
        cases = defaultdict(dict)
        for r in rows:
            if r["panel"] == p and r["label"] in methods:
                cases[r["i"], r["turn"]][r["label"]] = r
        buckets = defaultdict(list)
        for q, items in sorted(cases.items()):
            ref = items["full"]
            buckets[ref["group"]].append([items[k]["f1"] for k in methods])
        done += np.mean([row for chunk in buckets.values() for row in chunk], axis=0)
        domains = {}
        for v in cases.values():
            row = v["full"]
            domains[row["group"]] = row.get("domain", 0)
        sums = np.asarray([np.sum(w, axis=0) for w in buckets.values()])
        counts = np.asarray([len(w) for w in buckets.values()])
        draw = []
        for tag in g.tm.GROUPS if p == "coqa" else [0]:
            group = [j for j, k in enumerate(buckets) if domains[k] == tag]
            draw.append(generator.choice(group, (10000, len(group))))
        table = np.hstack(draw)
        assert table.shape[1] == len(counts)
        overall += sums[table].sum(axis=1) / counts[table].sum(1, keepdims=True)
    for i, k in enumerate(methods[1:], 1):
        pair = report["overall"][k]
        compare(pair["delta"], (done[0] - done[i]) / 3)
        result = np.quantile((overall[:, 0] - overall[:, i]) / 3, [0.025, 0.975])
        for a, b in zip(result, pair["interval"], strict=True):
            compare(a, b)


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
        enough
        and all(report["overall"][k]["interval"][0] > 0 for k in ("branches", "warm"))
    )
    admitted = []
    for arm in ("full", "branches", "warm"):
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
        s.previous.R / "check.py",
        s.R / "seal.py",
        s.path("result"),
    )
    report = s.read("result", pin)
    assert report["seed"] == 30270103 and report["draws"] == 10000
    data, peak = verify(report)
    error, count = confirm(data, report)
    combined(data, report)
    count += 2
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
