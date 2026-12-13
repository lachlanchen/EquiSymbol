"""Paired family and form resampling for the additional Chinese requests."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
from time import perf_counter
import sys
import numpy as np

from research import score_stream_retention as score
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows
from research.emit_stream_inline import cpu, receipt

PUB = score.emit.panel.PUB
ARMS = score.emit.METHODS
LIVE = score.emit.RANGES
RESULT = PUB / "result.json"


@lru_cache(None)
def weights(n):
    data = np.random.Generator(np.random.PCG64(841802)).integers(n, size=(10000, n))
    return np.array([np.bincount(u, minlength=n) for u in data], dtype=np.float64)


def delta(diffs, items, field, expected):
    keys = np.array([r[field] for r in items])
    n, count = np.unique(keys, return_counts=True)
    assert len(n) == expected and list(n) == list(range(expected)) and count.min() == count.max()
    means = np.bincount(keys, weights=diffs) / count
    values = weights(len(n)) @ means / len(n)
    assert abs(means.mean() - np.mean(diffs)) < 1e-12
    return list(map(float, np.percentile(values, [2.5, 97.5])))


def measure(items, metric):
    values = {k: np.array([r["rows"][k][metric] for r in items], dtype=np.int32) for k in ARMS}
    paired = {}
    for other in ARMS[:-1]:
        d = values["retained"] - values[other]
        paired[other] = dict(
            gain=int((d == 1).sum()),
            loss=int((d == -1).sum()),
            mean=float(d.mean()),
            family=delta(d, items, "family", 256),
            form=delta(d, items, "form", 32),
        )
    return dict(n=len(items), count={k: int(v.sum()) for k, v in values.items()}, retained_minus=paired)


def pooled(batch, fields, controls):
    return dict(
        n=len(batch),
        hits={k: {f: sum(r["rows"][k][f] for r in batch) for f in fields} for k in controls},
    )


def groups(rows, key):
    books = defaultdict(list)
    for row in rows:
        books[key(row)].append(row)
    return books


def joint(rows, key, n, fields, names=LIVE):
    out = []
    for bucket in groups(rows, key).values():
        assert len(bucket) == n
        r = bucket[0]
        out.append(
            dict(
                **{f: r[f] for f in ("family", "form", "cluster") if f in r},
                rows={
                    arm: {field: all(x["rows"][arm][field] for x in bucket) for field in fields}
                    for arm in names
                },
            )
        )
    return out


def stages(fresh):
    assert len(fresh) == 1024
    data = groups(fresh, lambda x: x["reverse"])
    for q in groups(fresh, lambda q: (q["form"], q["family"])).values():
        assert len(q) == 2 and {x["reverse"] for x in q} == {0, 1}
    fields = tuple(score.ref.METRICS) + ("returned",)
    both = joint(fresh, lambda q: (q["form"], q["family"]), 2, fields, ARMS)
    result = {}
    for name, items in [("primary", data[0]), ("reverse", data[1]), ("both", both)]:
        assert len(items) == 512
        rates = pooled(items, fields, ARMS)
        stats = {f: measure(items, f) for f in ("title", "main", "pictures", "grounded")}
        rates.update(contrasts=stats)
        result[name] = rates
    failures = {}
    for k in ARMS:
        events = Counter()
        for r in fresh:
            v = r["rows"][k]
            if not v["entry"]:
                events["wrong_page" if v["returned"] else "no_page"] += 1
            elif not v["ended"] or not v["valid"]:
                events["text_or_stop"] += 1
            elif not v["name"] or not v["tone"]:
                events["title_or_tone"] += 1
            elif v["reversed"]:
                events["swapped_pictures"] += 1
            elif not v["pictures"]:
                events["other_picture_error"] += 1
            else:
                assert v["main"]
                events["illustrated"] += 1
        assert sum(events.values()) == 1024
        failures[k] = dict(
            first_failure=dict(events),
            overlong=sum(r["detail"][k]["over"] for r in fresh),
            extra_title_hits=sum(r["rows"][k]["title"] and not r["rows"][k]["entry"] for r in fresh),
            main_wrong_page=sum(r["rows"][k]["main"] and not r["rows"][k]["entry"] for r in fresh),
        )
    result.update(
        errors=failures,
        by_form={
            str(f): pooled(sub, ("title", "main"), ARMS)
            for f, sub in groups(data[0], lambda x: x["form"]).items()
        },
    )
    return result


def earlier(rows):
    batches = groups(rows, lambda x: x["task"])
    previous = {}
    fields = ("title", "entry", "returned")
    for key, items in batches.items():
        if key not in ("ink", "replaced", "name", "stages"):
            previous[key] = pooled(items, fields, LIVE)
    for route, parts in (("both_origins", ("word-en", "word-zh")), ("competition", ("first", "last"))):
        common = joint([x for p in parts for x in batches[p]], lambda x: x["id"], 2, fields)
        previous[route] = pooled(common, fields, LIVE)
    all_four = []
    for language in ("en", "zh"):
        same = [r for r in batches["stages"] if r["lang"] == language]
        for direction in (0, 1):
            part = [r for r in same if r["reverse"] == direction]
            assert len(part) == 256
            previous[f"stages_{language}_{direction}"] = pooled(part, fields, LIVE)
        both = joint(same, lambda r: r["id"], 2, fields)
        previous[f"stages_{language}_both"] = pooled(both, fields, LIVE)
        for kind in ("name", "ink", "replaced"):
            n = 2 if kind == "replaced" else 4
            sub = [r for r in batches[kind] if r["lang"] == language]
            four = joint(sub, lambda r: r["cluster"], n, ("span",))
            assert len(four) == 128
            previous[f"{kind}_{language}"] = pooled(four, ("span",), LIVE)
            if n == 4:
                all_four.extend(four)
    previous["sixteen"] = pooled(joint(all_four, lambda x: x["cluster"], 4, ("span",)), ("span",), LIVE)
    return previous


def decide(m, b):
    main = m["primary"]["contrasts"]

    def better(metric, vs):
        return all(main[metric]["retained_minus"][vs][k][0] > 0 for k in ("family", "form"))

    def kept(label, key="title"):
        obs = b[label]
        return 100 * (obs["hits"]["paired"][key] - obs["hits"]["retained"][key]) <= 3 * obs["n"]

    checks = {
        "complete_spell": better("main", "spell"),
        "higher_than_paired": main["main"]["retained_minus"]["paired"]["mean"] > 0,
    }
    for language in ("en", "zh"):
        for what in ("name", "ink", "replaced"):
            k = what + "_" + language
            checks[k] = kept(k, "span")
    for k in (
        "last",
        "listed",
        "absent",
        "dureader",
        "word-zh",
        "word-en",
        "both_origins",
        "direct-en",
        "stages_en_0",
        "stages_en_1",
        "stages_en_both",
    ):
        checks[k] = kept(k)
    p = b["absent"]["hits"]
    checks["absent_pages"] = p["retained"]["returned"] <= p["paired"]["returned"] + 2
    return dict(checks=checks, option=all(checks.values()), default="spell")


def run(pin):
    start = perf_counter()
    cg = cpu()
    assert __debug__ and pin and not RESULT.exists() and sha(score.REPORT) == pin
    m = read(score.REPORT)
    assert m["freeze"] == sha(score.emit.FREEZE) and m["roster"] == sha(score.emit.panel.SELECTION)
    assert m["old_measurements"] == sha(score.previous.REPORT) and all(
        sha(k) == v for k, v in m["code"].items()
    )
    records = list(load_rows(score.SCORES, m["scores"]))
    assert len(records) == score.emit.TOTAL == m["n"]
    assert m["insertions"] == sha(score.old.REPORT)
    base = earlier(records[:5234])
    inserted = records[5234 : score.emit.OLD]
    assert len(inserted) == 1024 and all(r["task"] == "inserted" for r in inserted)
    for name, j in [("first", 0), ("reverse", 1)]:
        base["inserted_" + name] = pooled(
            [r for r in inserted if r["reverse"] == j], ("title", "entry", "returned"), LIVE
        )
    trial = stages(records[score.emit.OLD :])
    original = read(score.emit.panel.SELECTION)
    assert len(original["cases"]) == 1024
    from research.stream_referents import ANSWERS

    families = read(ANSWERS)["entries"]
    assert sha(ANSWERS) == read(score.emit.panel.old.RESERVE)["answers"]
    trial["primary_splits"] = {}
    for group, items in groups(
        records[score.emit.OLD :: 2], lambda r: (families[r["family"]]["prior"], r["form"] < 16)
    ).items():
        assert all(not r["reverse"] for r in items)
        trial["primary_splits"][group[0] + ("_full" if group[1] else "_brief")] = pooled(
            items, score.ref.METRICS, ARMS
        )
    assert sum(batch["n"] for batch in trial["primary_splits"].values()) == 512
    verdict = decide(trial, base)
    write(
        RESULT,
        dict(
            measurements=pin,
            script=sha(__file__),
            earlier=base,
            new=trial,
            decision=verdict,
            seed=841802,
            draws=10000,
            cost=receipt(cg, start),
        ),
    )
    print(sha(RESULT), verdict, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
