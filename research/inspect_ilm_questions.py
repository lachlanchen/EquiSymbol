"""Describe response to question changes on two existing bilingual print panels."""

from collections import defaultdict, Counter
from hashlib import sha256
import sys
from time import perf_counter

from research import grade_ilm_prediction as g
from research.ilm_question_pattern import stratum
from research.stream_legend import sha, read, write

PUB = g.RESULT.parent / "questions"
RESULT = PUB / "result.json"
MODES = ("effect", "detached")
CLEAR = {"when", "where", "who"}


def address():
    extra = g.run.prior.base.extra
    assert (
        sha(extra.REPORT) == g.run.prior.base.FRESH
        and sha(extra.RESPONSE) == read(extra.REPORT)["references"]
    )
    _, pool = extra.prior.census.screened(extra.SCREENED)
    asks = {x["rank"]: x for x in pool}
    assert len(asks) == len(pool)
    entries = {}
    for row in read(extra.RESPONSE):
        item = asks[row["rank"]]
        assert sha256(item["id"].encode()).hexdigest() == row["addresses"]
        assert (
            item["language"] == row["language"]
            and row["text"] == item["context"]
            and row["group"] == item["group"]
        )
        gold = {tuple(a) for sites in row["answers"].values() for a in sites}
        assert gold
        entries["extra", row["index"]] = (
            item["language"],
            stratum(item["question"], item["language"]),
            gold,
        )

    old = g.old.prior.primary.old
    assert sha(old.sources.KEY) == read(old.sources.REPORT)["references"]
    for row, refs in zip(
        old.sources.inputs(old.pictures.data.SOURCES), read(old.sources.KEY), strict=True
    ):
        lang = row["language"]
        assert row["index"] == refs["index"]
        for j, (q, options) in enumerate(zip(row["questions"], refs["labels"], strict=True)):
            key = 6 * row["index"] + 2 + j
            gold = set(g.old.prior.primary.earlier.occurrences(row["context"], options))
            assert gold
            entries["mixed", key] = (lang, stratum(q, lang), gold)
    assert len(entries) == 1203 + 1026
    return entries, dict(
        extra=sha(extra.REPORT),
        screen=extra.SCREENED,
        mixed=sha(old.sources.REPORT),
        references=sha(old.sources.KEY),
    )


def region(site, gold):
    if site in gold:
        return "exact"
    if any((site[0] == i) ^ (site[1] == j) for i, j in gold):
        return "one_edge"
    if any(max(site[0], i) < min(site[1], j) for i, j in gold):
        return "interior_overlap"
    return "disjoint"


def take(e, k):
    d = e["arms"][k]
    return (d["left"], d["right"])


def main(plan, pin):
    start = perf_counter()
    cg = g.cpu()
    if not __debug__ or RESULT.exists() or sha(PUB / "plan.md") != plan or sha(g.RESULT) != pin:
        raise ValueError("preserve original evidence")
    report = read(g.RESULT)
    addr, src = address()
    base, erased = {}, {}
    for row in g.load_rows(g.LEDGER, report["ledger"]):
        s = row["section"]
        if s not in {"mixed", "extra"}:
            continue
        key = s, row["uid"]
        group = erased if row["view"] == "erased" else base
        assert row["language"] == addr[key][0] and key not in group
        group[key] = row
    assert base.keys() == erased.keys() == addr.keys()
    grouped = defaultdict(lambda: defaultdict(Counter))
    pairs = defaultdict(lambda: defaultdict(Counter))
    for key, (lang, kind, sites) in addr.items():
        s, i = key
        entry = base[key]
        assert entry["p_pixels"] == erased[key]["p_pixels"]
        for name in MODES:
            for seed in report["seeds"]:
                tag = f"{name}-{seed}"
                x, y = take(entry, tag), take(erased[key], tag)
                assert entry["arms"][tag]["exact"] == (x in sites)
                assert erased[key]["arms"][tag]["exact"] == (y in sites)
                for flag in ("all", kind):
                    out = grouped[f"{s}/{lang}/{flag}"][tag]
                    out[region(x, sites)] += 1
                    out["n"] += 1
                    out["erased"] += int(y in sites)
                    out["unchanged"] += int(x == y)
                if s != "mixed" or i % 6 != 2:
                    continue
                other = s, i + 1
                assert lang == addr[other][0] and entry["p_pixels"] == base[other]["p_pixels"]
                k, t = addr[other][1:]
                v = take(base[other], tag)
                if k in CLEAR and kind in CLEAR:
                    marker = "distinct" if k != kind else "similar"
                else:
                    marker = "untyped"
                for flag in ("all", marker):
                    tab = pairs[f"{lang}/{flag}"][tag]
                    tab.update(
                        n=1,
                        both=int(x in sites and v in t),
                        same=int(x == v),
                        neither=int(x not in sites and v not in t),
                        returned_other=int((x in t and x not in sites) or (v in sites and v not in t)),
                        swapped=int(x in t and v in sites),
                        shared_gold=int(bool(sites & t)),
                    )
    for s in ("mixed", "extra"):
        for lang in ("en", "zh"):
            panel = grouped[f"{s}/{lang}/all"]
            for v, metric in [(s if s == "mixed" else "same", "exact"), ("erased", "erased")]:
                a = report["single"][f"{s}/{v}/{lang}"]
                for name in MODES:
                    series = [panel[f"{name}-{seed}"] for seed in report["seeds"]]
                    assert [c[metric] for c in series] == a["by_seed"][name] and all(
                        c["n"] == a["n"] for c in series
                    )
    out = dict(
        plan=plan,
        prior=pin,
        inputs=src,
        ledger=report["ledger"],
        code={
            f: sha(f) for f in ("research/ilm_question_pattern.py", "research/inspect_ilm_questions.py")
        },
        seeds=report["seeds"],
        patterns=grouped,
        changes=pairs,
        cost=g.receipt(cg, start),
    )
    assert out["cost"]["swap_bytes"] == 0
    write(RESULT, out)
    print(sha(RESULT), out["cost"])


if __name__ == "__main__":
    main(*sys.argv[1:])
