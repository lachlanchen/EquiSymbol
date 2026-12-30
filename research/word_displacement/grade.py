"""Locate and verify every emitted mark, then join to the human answers."""

from __future__ import annotations
import os
import sys
import numpy as np
from research.page_memory import grade as baseline, scans, seal
from research.stream_legend import read, write, sha
from research.stream_exam_kit import save_rows, load_rows
from research.one_field import metrics
from . import emit as e

SEED = 611046
DRAWS = 10000
OUT = e.l.OUT / "result.json"
ROWS = e.l.WORK / "scores.gz"
NAMES = (*e.NAMES, "page")


def verify(pin, control):
    if (
        not __debug__
        or not pin
        or not control
        or sha(e.OUT) != pin
        or sha(baseline.OUT) != control
    ):
        raise ValueError("Two matching release receipts required")
    receipt = read(e.OUT)
    b = receipt["bindings"]
    assert receipt["complete"] and b == e.bind(*b["inputs"])
    original = read(baseline.OUT)
    assert (
        original["complete"] and original["bindings"]["freeze"] == b["pages"]["source"]
    )
    assert receipt["files"]["images"] == sha(e.IMAGES)
    items, anchors, prior = e.pages.data(b["pages"])
    saved = list(load_rows(e.ROWS, receipt["files"]["rows"]))
    grades = list(load_rows(baseline.PAGES, original["files"]["documents"]))
    assert len(saved) == len(grades) == len(anchors) == 5349
    layouts = {}
    source, raw, observed = items[:3]
    with e.d.witness.Store(e.IMAGES) as store:
        for pid, queries in e.d.doc.index(source).items():
            other = queries[0]["donor"]
            assert other != pid
            sheets = {k: e.d.doc.reconstruct(raw[k], observed[k]) for k in (pid, other)}
            for x in queries:
                i = x["index"]
                assert x["donor"] == other
                assert saved[i]["source"] == {k: x[k] for k in e.FIELDS}
                assert all(
                    x[k] == grades[i][k] for k in ("index", "id", "clean", "document")
                )
                responses = saved[i]["outputs"]
                assert set(responses) == set(e.NAMES)
                for name, reply in responses.items():
                    page = other if name == "exchange" else pid
                    old = anchors[i]["outputs"][
                        name if name in ("exchange", "erased") else "page"
                    ]["auto"]
                    actual = reply["auto"]
                    seal.bind_camera(layouts, page, actual)
                    assert old["camera"] == actual["camera"]
                    if actual["camera"] == "lines":
                        e.d.records.verify(store, actual)
                        assert e.pages.endpoint(actual) == e.pages.endpoint(old)
                    assert set(reply) == (
                        {"auto", "prescribed"}
                        if actual["camera"] == "lines"
                        else {"auto"}
                    )
                    scan = e.d.records.programmed(reply)
                    assert scan["camera"] == "scan" and scan["logit"] == actual["logit"]
                    store.replay(
                        {k: v for k, v in scan.items() if k not in ("camera", "logit")},
                        sheets[page],
                        x["length"],
                    )
                responses["page"] = anchors[i]["outputs"]["page"]
    return saved, grades, prior


def compare(rows, draws=DRAWS):
    if not rows:
        return None
    data = [{k: x["scores"][k]["anls"] for k in NAMES} for x in rows]
    history = [x["document"] for x in rows]
    contrasts = [("over_" + x, "difference", x) for x in NAMES if x != "difference"]
    result = metrics.summarize(
        history,
        data,
        contrasts,
        draws=draws,
        rng=np.random.Generator(np.random.PCG64(SEED)),
    )
    result["exact"] = {
        k: {y: sum(x["scores"][k][y] for x in rows) for y in ("exact", "literal")}
        for k in NAMES
    }
    result["transitions"] = {}
    for _, left, right in contrasts:
        diff = [x[left] - x[right] for x in data]
        result["transitions"][right] = dict(
            better=sum(v > 0 for v in diff),
            worse=sum(v < 0 for v in diff),
            tie=sum(v == 0 for v in diff),
        )
    return result


def assess(rows, draws=DRAWS):
    report = dict(
        all=compare(rows, draws),
        clean=compare([r for r in rows if r["clean"]], draws),
        absent=compare([r for r in rows if r["windows"] == 0], draws),
        single=compare([r for r in rows if r["windows"] == 1], draws),
        multiple=compare([r for r in rows if r["windows"] > 1], draws),
    )
    primary = report["clean"]["measures"]
    full = report["all"]["measures"]
    checks = dict(
        unseen_page=primary["over_page"]["interval"][0] > 0,
        unseen_sum=primary["over_sum"]["interval"][0] > 0,
        erased=full["over_erased"]["interval"][0] > 0,
        exchange=full["over_exchange"]["interval"][0] > 0,
        overall=full["over_page"]["mean"] >= 0,
    )
    return dict(groups=report, gates=checks, eligible=all(checks.values()))


def main(pin, control):
    os.umask(0o077)
    cg, t = e.d.c.setup((OUT, ROWS), cpu=True)
    answers, previous, prior = verify(pin, control)
    # First use of organizer text after the four-arm joint release and pixel checks.
    references = scans.s.earlier.official(prior)
    rows = []
    for item, old, gold in zip(answers, previous, references, strict=True):
        scores = {
            k: scans.s.row_score(v["auto"], gold) for k, v in item["outputs"].items()
        }
        assert scores["page"] == old["scores"]["page"]
        assert set(scores) == set(NAMES)
        rows.append(
            dict(
                **{k: old[k] for k in ("index", "id", "document", "clean", "windows")},
                scores=scores,
            )
        )
    assert len(rows) == 5349 and sum(x["clean"] for x in rows) == 1897
    h = save_rows(ROWS, rows)
    assert rows == list(load_rows(ROWS, h))
    result = assess(rows)
    write(
        OUT,
        dict(
            **result,
            complete=True,
            rows=h,
            bindings=dict(
                program=sha(__file__),
                responses=pin,
                previous=control,
                metrics=sha(metrics.__file__),
                score=sha(scans.s.__file__),
                original=sha(scans.s.earlier.__file__),
            ),
            seed=SEED,
            draws=DRAWS,
            cost=e.d.c.cpu_cost(cg, t),
        ),
    )
    print("verified", result["eligible"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
