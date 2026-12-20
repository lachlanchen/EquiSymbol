"""Same original prompts, page choices, stops and metrics. No retention selection."""

from collections import Counter, defaultdict
import math

from research.visual_dialogue import grade as pages
from research.visual_retention import report as earlier
from . import analysis as a
from .free import ARMS, EVERYDAY, PAGES, EDITION, EARLIER, p, c, loss


def everyday(meta, digest):
    result = c.read(p.v.E / "result.json", digest)
    assert result["freeze"] == EARLIER
    c.verify(result["bindings"])
    original = list(c.consume(p.v.W / "grades.jsonl.gz", result["rows"]))
    panel, raw = earlier.open_all(EARLIER)
    refs, judge, _ = earlier.gold(panel)
    records = a.outputs(meta, EVERYDAY)
    assert all(x.keys() == raw["predict"].keys() for x in records.values())
    records["predict"] = raw["predict"]
    items = []
    for x, prior in zip(panel, original, strict=True):
        k, t = x["id"], x["task"]
        assert (k, t) == (prior["id"], prior["task"])
        grades = {
            arm: {
                v: earlier.rate(t, records[arm].get((k, v)), refs[k], judge)
                for v in p.s.VIEWS
            }
            for arm in ARMS
        }
        assert grades["predict"] == prior["scores"]["predict"]
        items.append(
            dict(
                id=k,
                task=t,
                overlap=x["overlap"],
                previous=x["previous"],
                scores=grades,
            )
        )
    return items, result


def everyday_metrics(items):
    table = {}
    for task, n in p.v.COUNTS.items():
        rows = [r for r in items if r["task"] == task]
        assert len(rows) == n
        results = defaultdict(dict)
        all_hits = defaultdict(dict)
        for arm in ARMS:
            for v in p.s.VIEWS:
                marks = [r["scores"][arm][v] for r in rows]
                results[arm][v] = earlier.describe(marks)
                all_hits[v][arm] = [s["hit"] for s in marks]
            paired = [
                x and y
                for x, y in zip(
                    all_hits["typed"][arm], all_hits["picture"][arm], strict=True
                )
            ]
            results[arm]["both"] = sum(paired)
            all_hits["both"][arm] = paired
        table[task] = dict(
            n=n,
            metrics=results,
            paired={v: a.contrasts(m) for v, m in all_hits.items()},
        )
    return table


def books(meta, digest):
    result = c.closed("result.json", digest)
    assert result["freeze"] == EDITION
    cases, old, keys = pages.open_panel(EDITION)
    fresh = a.outputs(meta, PAGES)
    assert all(x.keys() == old["predict"].keys() for x in fresh.values())
    prior = list(c.consume(pages.SCORES, result["scores"]))
    assert list(pages.evaluate(cases, old, keys)) == prior
    for item, case, truth in zip(prior, cases, keys, strict=True):
        for arm, m in fresh.items():
            item["scores"][arm] = {
                v: pages.rate(m[item["id"], v], case, truth["answers"])
                for v in item["scores"]["predict"]
            }
        item["scores"] = {k: item["scores"][k] for k in ARMS}
    return prior, result


def page_unit(rows):
    task = rows[0]["task"]
    families = defaultdict(list)
    for j, row in enumerate(rows):
        assert row["task"] == task
        families[row["family"]].append(j)
    paired = task in pages.PAIRED
    if paired:
        assert all(
            len(ids) == 2 and {rows[j]["slot"] for j in ids} == {0, 1}
            for ids in families.values()
        )
    metrics = defaultdict(dict)
    endpoints = defaultdict(dict)
    for arm in ARMS:
        for v in rows[0]["scores"][arm]:
            m = [r["scores"][arm][v] for r in rows]
            if paired:
                values = [
                    float(all(m[j]["exact"] for j in ids)) for ids in families.values()
                ]
            else:
                values = [
                    math.fsum(m[j]["score"] for j in ids) / len(ids)
                    for ids in families.values()
                ]
            endpoints[v][arm] = values
            count = dict(
                exact=sum(x["exact"] for x in m),
                score=math.fsum(x["score"] for x in m) / len(m),
                family_mean=math.fsum(values) / len(values),
                clean=sum(x["clean"] for x in m),
                blank=sum(x["blank"] for x in m),
                malformed=sum(x["malformed"] for x in m),
                stops=Counter(x["stop"] for x in m),
                feedback=sum(x["feedback"] for x in m),
                glyphs=sum(x["size"] for x in m),
                changed=sum(
                    x["output"] != r["scores"][arm][pages.PRIMARY]["output"]
                    for r, x in zip(rows, m, strict=True)
                ),
            )
            if paired:
                count["both"] = int(sum(values))
                count["different"] = sum(
                    len({m[i]["output"] for i in ids}) > 1 for ids in families.values()
                )
            metrics[arm][v] = count
    return dict(
        n=len(rows),
        families=len(families),
        metrics=metrics,
        paired={v: a.contrasts(arms) for v, arms in endpoints.items()},
    )


def page_metrics(items):
    tasks = defaultdict(list)
    for r in items:
        task = r["task"]
        sub = task + "/" + r["subset"]
        tasks[sub].append(r)
        if task in pages.PAIRED:
            tasks[task].append(r)
        if task == "reading":
            tasks[task + "/" + r["language"]].append(r)
        if task == "wmt22":
            tasks[sub + "/" + r["genre"]].append(r)
    return {k: page_unit(seq) for k, seq in tasks.items()}


def preserved(every, books):
    values = defaultdict(dict)
    for task, table in every.items():
        for v in p.s.VIEWS:
            for arm in ARMS:
                values[arm][task + "/" + v] = (
                    table["metrics"][arm][v]["hit"] / table["n"]
                )
    for name in ("reading", "book", "wmt22/en-zh", "wmt22/zh-en"):
        t = books[name]
        for arm in ARMS:
            for v, stats in t["metrics"][arm].items():
                if v == "replacement":
                    continue
                values[arm][name + "/" + v] = (
                    stats["both"] / t["families"]
                    if name in pages.PAIRED
                    else stats["score"]
                )
    checks = {}
    for arm in loss.MODES:
        delta = {k: x - values["predict"][k] for k, x in values[arm].items()}
        checks[arm] = dict(
            delta=delta,
            losses=[k for k, x in delta.items() if x < -0.02 - 1e-12],
            passed=all(x >= -0.02 - 1e-12 for x in delta.values()),
        )
    return checks


def compare(meta, old_every, old_pages):
    general, truth = everyday(meta, old_every)
    baseline = everyday_metrics(general)
    assert baseline.keys() == truth["cohorts"].keys()
    for k, x in baseline.items():
        assert x["metrics"]["predict"] == truth["cohorts"][k]["metrics"]["predict"]
    reading, reference = books(meta, old_pages)
    metrics = page_metrics(reading)
    assert metrics.keys() == reference["metrics"].keys()
    for k, x in metrics.items():
        assert x["metrics"]["predict"] == reference["metrics"][k]["metrics"]["predict"]
    return (
        dict(everyday=baseline, pages=metrics, checks=preserved(baseline, metrics)),
        general,
        reading,
    )
