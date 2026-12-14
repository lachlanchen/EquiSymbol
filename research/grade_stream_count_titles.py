"""One guarded join for all original and new picture-title requests."""

from __future__ import annotations
from collections import defaultdict, Counter
from functools import lru_cache
import sys
from time import perf_counter

import numpy as np
from research import grade_stream_question_transfer as baseline, emit_stream_count_titles as raw
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, write, read

DOC = raw.fit.data.PUB / "result.json"
CONTROL = "7e5844d399af1d435bd7f002e7cdce1405c3cddf00e973897e121431f8dee850"
SEED = 8123117
ARMS = raw.arms


def ledger(name):
    return raw.fit.data.HOME / (name + "-scores.jsonl.gz")


@lru_cache(maxsize=5)
def draws(n):
    return np.random.default_rng(SEED).integers(n, size=(10000, n))


def metrics(rows, paired):
    unit = 2 if paired else 1
    n = len(rows)
    assert n > 0 and n % unit == 0
    if paired:
        assert all(r["pair"] == i // 2 for i, r in enumerate(rows))
    sampling = draws(n // unit)
    keys = list(rows[0]["scores"]["counts"])
    arrays = {k: np.array([[int(r["scores"][k][v]) for v in keys] for r in rows]) for k in ARMS}
    result = {}
    for method in ARMS[:-1]:
        d = arrays["counts"] - arrays[method]
        low, high = np.quantile(
            d.reshape(n // unit, unit, -1).mean(1)[sampling].mean(1), [0.025, 0.975], axis=0
        )
        for j, key in enumerate(keys):
            if key not in result:
                result[key] = dict(
                    n=n,
                    units=n // unit,
                    hits={a: int(m[:, j].sum()) for a, m in arrays.items()},
                    changes={},
                )
            result[key]["changes"][method] = dict(
                gains=int((d[:, j] > 0).sum()),
                losses=int((d[:, j] < 0).sum()),
                delta=float(d[:, j].mean()),
                interval=[float(low[j]), float(high[j])],
            )
    return result


def paired(a, b, keys):
    out = []
    for first, second in zip(a, b, strict=True):
        assert first["tag"]["ordinal"] == second["tag"]["ordinal"]
        hit = {
            arm: {k: first["scores"][arm][k] and second["scores"][arm][k] for k in keys} for arm in ARMS
        }
        out.append(dict(scores=hit, pair=second.get("pair")))
    return out


def report(rows, fresh):
    task = defaultdict(list)
    for r in rows:
        route = r["tag"]["route"]
        task[route].append(r)
        if route in ("direct-zh", "direct-en"):
            task[route + "/" + r["cohort"]].append(r)
    for k, v in task.items():
        assert len(v) == len({row["tag"]["group"] for row in v})
    pairs = {"first", "last", "substitute", "competition", "subject_change"}
    if task.get("substitute"):
        standard = task["direct-zh/typed"]
        for i, r in enumerate(task["substitute"]):
            assert standard[i ^ 1]["key"] == r["key"] != standard[i]["key"]
        task["subject_change"] = paired(standard, task["substitute"], baseline.OBJECTS)
        task["competition"] = paired(task["first"], task["last"], baseline.OBJECTS)
    if task.get("direct-zh"):
        task["both_languages"] = paired(task["direct-zh"], task["direct-en"], baseline.ref.METRICS)
    if task.get("word-en"):
        task["both_origins"] = paired(task["word-en"], task["word-zh"], baseline.OBJECTS)
    return {
        k: metrics(v, k in pairs or (fresh and (k.startswith("direct-") or k == "both_languages")))
        for k, v in task.items()
        if v
    }


def decide(earlier, new):
    def above(s, k, v, c="spell", d=-0.05):
        return k in s and s[k][v]["changes"][c]["interval"][0] > d

    def level(s, k, v):
        return (s[k][v]["hits"]["counts"] / s[k][v]["n"]) if k in s else 0

    def point(s, c):
        return s["direct-zh"]["main"]["changes"][c]["delta"] if "direct-zh" in s else -1

    repeat = {
        "power": new.get("direct-zh", {}).get("main", {}).get("n", 0) >= 64,
        "fresh_student": above(new, "direct-zh", "main", "student", 0),
        "fresh_disabled": above(new, "direct-zh", "main", "disabled", 0),
        "earlier_student": point(earlier, "student") >= 0,
        "earlier_disabled": point(earlier, "disabled") >= 0,
    }
    gate = dict(
        original_families=earlier["direct-zh"]["main"]["n"] >= 160,
        majority_chinese=level(earlier, "direct-zh", "main") > 0.5,
        majority_english=level(earlier, "direct-en", "main") > 0.5,
        above_student=above(earlier, "direct-zh", "main", "student", 0),
        listed=above(earlier, "listed", "title"),
        english_origins=above(earlier, "word-en", "title"),
        chinese_origins=above(earlier, "word-zh", "title"),
        pictures=earlier["drawing"]["main"]["n"] < 96 or above(earlier, "drawing", "main"),
        false_returns=earlier["absent"]["returned"]["changes"]["spell"]["delta"] <= 0.05,
    )
    for tag, t in zip(raw.PANELS, (earlier, new), strict=True):
        gate[tag + "_zh"] = above(t, "direct-zh", "main", "spell", 0)
        gate[tag + "_en"] = above(t, "direct-en", "main")
        gate[tag + "_evidence"] = above(t, "direct-zh", "grounded")
        gate[tag + "_competition"] = level(t, "competition", "title") >= 0.90
        gate[tag + "_change"] = level(t, "subject_change", "title") >= 0.90
    return dict(
        confirmed=all(repeat.values()),
        replace=all(repeat.values()) and all(gate.values()),
        primary=repeat,
        other=gate,
    )


def verify_replay(rows):
    assert sha(baseline.RESULT) == CONTROL
    info = read(baseline.RESULT)
    assert info["freeze"] == raw.fit.data.ARCHIVE
    audit = Counter()
    for previous, current in zip(load_rows(baseline.SCORES, info["scores"]), rows, strict=True):
        assert previous["tag"] == current["tag"]
        for arm in ("student", "spell"):
            audit[arm + "_literal"] += int(
                previous["details"][arm]["literal"] == current["details"][arm]["literal"]
            )
            audit[arm + "_marks"] += int(previous["scores"][arm] == current["scores"][arm])
        audit["n"] += 1
    return audit


def main(pin):
    start = perf_counter()
    group = cpu()
    assert not DOC.exists()
    freeze, cohorts = raw.complete(pin)
    old = read(baseline.PANEL)
    assert sha(baseline.TRUTH) == old["truth"]
    a, _ = baseline.ref.Model.load(
        baseline.ref.DEPLOY,
        device="cpu",
        expected=freeze["bindings"]["setup"]["writer"]["parent"]["card"],
    )
    home = a.model.shelf
    results = {}
    try:
        with baseline.reader("test", pictures=False) as test:
            shelves = dict(fit=home, test=test)
            assert {k: s.identity for k, s in shelves.items()} == freeze["bindings"]["setup"]["indices"]
            for name, (requests, m) in zip(raw.PANELS, cohorts, strict=True):
                fresh = name == "additional"
                answers = read(raw.fit.data.HOME / raw.fit.panel.LOCAL[2] if fresh else baseline.TRUTH)
                source = raw.restore_panel(name, freeze["output"][name]["digest"], requests)
                rows = []
                for q, z, w, r in zip(requests, m["cases"], answers["words"], source, strict=True):
                    a.model.shelf = shelves[z["index"]]
                    record = baseline.grade(a, r, q["body"], z, w, m, answers)
                    rows.append(record)
                    if len(rows) % 250 == 0:
                        print(name, len(rows), round(perf_counter() - start, 2), flush=True)
                if not fresh:
                    audit = verify_replay(rows)
                result = report(rows, fresh)
                results[name] = dict(
                    metrics=result,
                    ledger=save_rows(ledger(name), rows),
                    selectors={k: sum(v["cost"][k] for v in rows) for k in ARMS},
                    replies=sum(r["responses"] for r in rows),
                )
    finally:
        a.model.shelf = home
        a.close()
    decision = decide(*(v["metrics"] for v in results.values()))
    assert sha(raw.DOC) == pin and not receipt(group, start)["swap_bytes"]
    write(
        DOC,
        dict(
            source=pin,
            control=CONTROL,
            arithmetic=sha(__file__),
            scorer=sha(baseline.__file__),
            condition=ARMS,
            seed=SEED,
            panels=results,
            decisions=decision,
            replay=audit,
            cost=receipt(group, start),
        ),
    )
    print(sha(DOC), decision, audit)


if __name__ == "__main__":
    main(*sys.argv[1:])
