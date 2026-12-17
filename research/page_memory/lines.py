"""Measure the impact of the automatic camera on all ordinary printed articles."""

from __future__ import annotations
from collections import defaultdict
from research.one_field import score_paragraphs as sp, metrics as m, records
from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha

from . import prints as p, scans

r = sp.r
KEYS = sp.KEYS
ARMS = ("page", "forced", "nominee", "erased", "question", "qwen")


def grade(b):
    info, replies, times = p.saved(b["paragraphs"])
    _, docs, pages, archive = p.originals(info["bindings"])
    assert sha(r.Y) == read(r.OUT)["targets"]
    tags = {q["id"]: q for q in read(r.Y)}
    support = read(p.selection.DEV)
    primary = info["bindings"]["language"]
    prev = load_rows(p.selection.ledger("development"), support["ledger"])
    compare = p.d.read(p.selection.grade.previous.OUT, support["generator"])
    fonts = {(lang, v): r.printer(lang, v) for lang in r.FONTS for v in r.VIEWS}
    clock = defaultdict(list)
    for event in times:
        clock[event["index"]].append(event)
    scored = []
    for i, (doc, old) in enumerate(zip(docs, prev, strict=True)):
        label = tags[doc["id"]]
        k = doc["key"]
        assert label["key"] == old["key"] == k and old["id"] == doc["id"]
        for view in r.VIEWS:
            photo, layout = fonts[k[:2], view].print(doc["passage"])
            pixel = sp.first.judge.r.old.encode(photo, "clean")
            score = sp.evaluate(photo, layout, doc["passage"], label["targets"])
            by = defaultdict(list)
            checks = []
            for n in range(i * 8, (i + 1) * 8):
                q = replies[n]
                if q["format"] != view:
                    continue
                assert q["ordinal"] == i and pixel == pages[q["page"]]
                j = q["slot"]
                auto = q["reply"]["auto"]
                forced = records.programmed(q["reply"])
                orig = old["scores"][sp.replay.native(primary, view, q["condition"])][j]
                current = score(forced, j)
                match = records.old_match(forced, archive[n]["reply"])
                agree = all(current[key] == orig[key] for key in (*KEYS, "sites", "strict"))
                if match:
                    assert agree
                checks.append(dict(byte=match, score=agree))
                if q["condition"] == "erased":
                    by["erased"].append(score(auto, j))
                else:
                    main = score(auto, j)
                    main["timing"] = [
                        dict(
                            ns=v["ns"],
                            sweep=v["sweep"],
                            identical=v["reply"] == auto,
                            **score(v["reply"], j),
                        )
                        for v in clock[n]
                    ]
                    assert len(main["timing"]) == 3 * int(q["clock"])
                    by["page"].append(main)
                    by["forced"].append(current)
                    by["nominee"].append(orig)
            by["qwen"] = old["scores"]["qwen-" + view]
            by["question"] = old["scores"]["qwen-question"]
            assert len(checks) == 4 and set(by) == set(ARMS)
            assert all([v["slot"] for v in group] == [0, 1] for group in by.values())
            scored.append(dict(id=doc["id"], key=k, format=view, checks=checks, scores=dict(by)))
        if (i + 1) % 64 == 0:
            print("verified original articles", i + 1, flush=True)
    assert len(scored) == 770
    return scored, info, compare


def population(rows, *, draws=m.DRAWS):
    rng = scans.generator()
    samples = []
    cohorts = {}
    contrasts = [
        (
            "page-" + k + "." + field + suf,
            "page." + field + suf,
            k + "." + ("exact" if k == "qwen" else field) + suf,
        )
        for k in ("forced", "nominee", "erased", "qwen")
        for field in KEYS
        for suf in ("", "_pair")
    ]
    contrasts.extend(
        [
            ("qwen-question.exact" + suf, "qwen.exact" + suf, "question.exact" + suf)
            for suf in ("", "_pair")
        ]
    )
    for k in r.NAMES:
        sample = [x for x in rows if x["key"] == k]
        ids = [x["id"] for x in sample]
        assert len(ids) == len(set(ids)) and len(ids) > 0
        cols = m.estimates(ids, [sp.flatten(x) for x in sample], contrasts, draws=draws, rng=rng)
        cohorts[k] = m.report(cols, 2 * len(ids), len(ids))
        samples.append((len(sample), cols))
    assert sum(n for n, x in samples) == len(rows)
    macro = {k: sum(x[k] for n, x in samples) / len(samples) for k in samples[0][1]}
    pooled = {k: sum(x[k] * n for n, x in samples) / len(rows) for k in samples[0][1]}
    return dict(
        cohorts=cohorts,
        macro=m.report(macro, len(rows) * 2, len(rows)),
        pooled=m.report(pooled, len(rows) * 2, len(rows)),
    )


def costs(rows, view, info, comparison):
    # Both public clocks apply the same rules, including the three repeated
    # Qwen predictions. Route names below adapt the shared calculation only.
    normalized = [
        dict(row, scores={"aligned": row["scores"]["page"], "qwen": row["scores"]["qwen"]})
        for row in rows
    ]
    result = sp.clock(
        normalized, view, dict(info, models=dict(aligned={"restore": info["restore"]})), comparison
    )
    result["measures"]["page"] = result["measures"].pop("aligned")
    return result


def decide(stats, layout):
    aggregate = stats["pooled"]["measures"]
    macro = stats["macro"]["measures"]
    base = min(s["measures"]["page-qwen.spelling"]["interval"][0] for s in stats["cohorts"].values())

    def keep(k):
        return all(
            aggregate["page-" + key + "." + k]["mean"] >= -0.01 - 1e-12 for key in ("forced", "nominee")
        )

    return dict(
        router=layout["routed"] * 100 >= layout["pages"] * 99,
        spelling=keep("spelling"),
        position=keep("exact"),
        sensitive=macro["page-erased.exact"]["interval"][0] > 0,
        comparator=macro["qwen-question.exact"]["interval"][0] > 0,
        weakest=base,
        equivalent=base >= -0.03 - 1e-12,
    )


def result(rows, report, comparison, *, draws=m.DRAWS):
    views = {}
    for v in r.VIEWS:
        subset = [x for x in rows if x["format"] == v]
        stats = population(subset, draws=draws)
        h = report["stats"][v]
        assert h["pages"] == len(subset)
        checks = [c for row in subset for c in row["checks"]]
        assert len(checks) == h["questions"]
        views[v] = dict(
            stats=stats,
            camera=h,
            checks=len(checks),
            same={k: sum(w[k] for w in checks) for k in ("byte", "score")},
            decision=decide(stats, h),
            cost=costs(subset, v, report, comparison),
        )

    def both(*items):
        return all(y["decision"][k] for y in views.values() for k in items)

    return dict(
        views=views,
        decision=dict(
            sharing=both("router", "spelling", "position"),
            matched=both("sensitive", "comparator", "equivalent"),
            hundred=all(y["cost"]["hundred"] for y in views.values()),
            individual=all(y["cost"]["individual"] for y in views.values()),
        ),
    )
