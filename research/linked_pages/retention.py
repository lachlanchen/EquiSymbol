"""Same original prompts, page choices, stops and metrics. No retention selection."""

from research.parallel_reading.retention import (
    everyday_metrics,
    page_metrics,
    preserved,
)
from research.visual_retention import selection

from research.visual_dialogue import grade as pages
from research.visual_retention import report as earlier
from . import closure
from .free import ARMS, EVERYDAY, PAGES, EDITION, EARLIER, c


def everyday(meta, digest):
    result = c.read(selection.E / "result.json", digest)
    assert result["freeze"] == EARLIER
    c.verify(result["bindings"])
    original = list(c.consume(selection.W / "grades.jsonl.gz", result["rows"]))
    panel, raw = earlier.open_all(EARLIER)
    refs, judge, _ = earlier.gold(panel)
    records = outputs(meta, EVERYDAY)
    assert all(x.keys() == raw["predict"].keys() for x in records.values())
    records["predict"] = raw["predict"]
    items = []
    for x, prior in zip(panel, original, strict=True):
        k, t = x["id"], x["task"]
        assert (k, t) == (prior["id"], prior["task"])
        grades = {
            arm: {
                v: earlier.rate(t, records[arm].get((k, v)), refs[k], judge)
                for v in selection.VIEWS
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


def books(meta, digest):
    result = c.closed("result.json", digest)
    assert result["freeze"] == EDITION
    cases, old, keys = pages.open_panel(EDITION)
    fresh = outputs(meta, PAGES)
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


def outputs(meta, family):
    by = {}
    for arm in meta["releases"][family]:
        rows = list(closure.records(meta, family, arm))
        items = {(r["id"], r["view"]): r["record"] for r in rows}
        assert len(items) == len(rows) == meta["replay"][family][arm]["calls"]
        by[arm] = items
    return by
