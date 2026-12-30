"""Joint reference access after closure of the three complete readers."""

from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import asdict
from itertools import chain
from zipfile import ZipFile
import json
import sys

import numpy as np

from equisymbol import optics
from research.scientific_reading import papers, study as sc
from research.paper_on_desk import (
    inputs,
    mapping as geom,
    grade as previous,
    study as ps,
)
from . import anchors, seal, sources, diagnostics as diag, study as s
from .study import c

MAP = "coordinates.jsonl.gz"
CREDIT = "credits.jsonl.gz"
SAMPLE = "diagnostic.jsonl.gz"
GROUPS = ("earlier", "new")
MODES = ("strict", "anchor")
BASIS = "models/glyph-stream/tiles/manifest.json"
NAMES = ("region", "lines", "predict")
PAIR = (
    ("lines", "region"),
    ("lines", "lines/displaced"),
    ("lines", "lines/bm25"),
    ("predict", "lines"),
    ("predict", "region"),
    ("predict", "predict/displaced"),
    ("region", "region/displaced"),
    ("predict", "predict/bm25"),
)


def checked(pin):
    review = s.read("seal", pin)
    assert review["verified"] and review["old"] == sources.OLD_SEAL
    assert len(review["freezes"]) == 5 and len(review["checked"]) == 5
    for stage, h in review["freezes"].items():
        doc = s.read(stage, h)
        assert (
            doc["downloads"] == review["downloads"]
            and doc["practice"] == review["practice"]
        )
        for name in doc["files"]:
            s.file(doc, name)
    seal.old()
    return review


def corpus(review, group):
    with ExitStack() as contexts:
        labels, files, streams = zip(*seal.catalogue(review, group), strict=True)
        assert labels == NAMES
        packs = {
            n: contexts.enter_context(ZipFile(f))
            for n, f in zip(labels, files, strict=True)
        }
        for (row, path, qs), *d in zip(
            sources.records(review["downloads"], group), *streams, strict=True
        ):
            assert all(row["id"] == x["id"] and len(qs) == x["count"] for x in d)
            sheets = [x["meta"]["sheets"] for x in d if not x["error"]]
            if sheets:
                assert all(v == sheets[0] for v in sheets)
            yield (
                row,
                path,
                qs,
                dict(zip(labels, d, strict=True)),
                packs,
                sheets[0] if sheets else [],
            )


def mapped(review):
    for group in GROUPS:
        for i, (row, path, qs, docs, z, sheets) in enumerate(corpus(review, group)):
            planes = map(asdict, geom.index(path, sheets)) if sheets else ()
            yield dict(group=group, id=row["id"], planes=list(planes))
            if i % 5 == 4:
                print("map", group, i + 1, flush=True)


def readbytes(f, key):
    data = f.read(key)
    assert c.digest(data) == key
    return data


def readings(planes, docs, archives):
    # The geometry is fixed independently of the camera. Keep failures as empty outputs.
    candidates = []
    region_names = (
        " " + json.loads(c.check(BASIS, optics.TILES).read_bytes())["alphabet"]
    )
    for method in ("lines", "predict"):
        current = []
        for region in docs[method]["regions"]:
            for row in region["rows"]:
                current.append(
                    (
                        region["page"],
                        region["field"],
                        row["number"],
                        region["rectangle"],
                        row["box"],
                    )
                )
        if current:
            if candidates:
                assert current == candidates
            else:
                candidates = current
    responses = {name: [] for name in NAMES}
    targets = []
    chosen = []
    for page, idx, line, region, box in candidates:
        rect = diag.absolute(region, box)
        truth = diag.written(planes[page - 1], rect)
        if not truth:
            continue
        chosen.append(
            dict(page=page, field=idx, line=line, area=region, box=box, absolute=rect)
        )
        targets.append(truth)
        for name in NAMES:
            text = ""
            doc = docs[name]
            if not doc["error"]:
                rec = doc["regions"][idx]
                assert rec["rectangle"] == region and rec["page"] == page
                if name == "region":
                    if rec["error"] is None:
                        cuts = np.frombuffer(
                            readbytes(archives[name], rec["cuts"]), "<i4"
                        ).reshape(-1, 6)
                        text = diag.named(diag.select(box, cuts.tolist()), region_names)
                else:
                    clause = next(v for v in rec["rows"] if v["number"] == line)
                    assert clause["box"] == box
                    cuts = np.frombuffer(
                        readbytes(archives[name], clause["cuts"]), "<i4"
                    ).reshape(-1, 6)
                    text = diag.named(diag.select(box, cuts.tolist()))
            responses[name].append(text)
        if len(chosen) == 32:
            break
    return dict(
        candidates=len(candidates),
        selected=chosen,
        methods={k: diag.summarize(targets, v) for k, v in responses.items()},
    )


def per_question(qno, qs, question, docs, index, mode):
    materials = {}
    scores = {}
    donor = inputs.partner(qno, qs)
    for method, doc in docs.items():
        answers = [
            index.annotation(a, mode, doc["regions"]) for a in question["answers"]
        ]
        materials[method] = [
            {k: r[k] for k in ("kind", "pages", "sites", "audit")} for r in answers
        ]
        for r in ("match", "bm25"):
            k = method if r == "match" else method + "/bm25"
            scores[k] = previous.route(doc, previous.ranked(doc, qno, r), answers)
        if donor is not None:
            scores[method + "/displaced"] = previous.route(
                doc, previous.ranked(doc, donor, "match"), answers, True
            )
    mapped = any(v["pages"] for v in materials["lines"])
    assert all(any(x["pages"] for x in v) == mapped for v in materials.values())
    return dict(donor=donor, mapped=mapped, answers=materials, methods=scores)


def ledger(review, coord, kind):
    mapping = iter(c.consume(s.W / MAP, coord))
    if kind == "credit":
        original = papers.original("dev")[1]
        priors = previous.earlier()
    for group in GROUPS:
        for i, (row, path, qs, docs, z, sheets) in enumerate(corpus(review, group)):
            layout = next(mapping)
            assert layout["group"] == group and layout["id"] == row["id"]
            planes = [geom.Plane(**v) for v in layout["planes"]]
            if kind == "diagnostic":
                yield dict(group=group, id=row["id"], **readings(planes, docs, z))
                continue
            index = anchors.Mapper(planes)
            for qno, (q, question) in enumerate(
                zip(qs, original[row["arxiv"]]["qas"], strict=True)
            ):
                assert q["key"] == c.digest(question["question_id"])
                results = {
                    mode: per_question(qno, qs, question, docs, index, mode)
                    for mode in MODES
                }
                yield dict(
                    group=group,
                    id=row["id"],
                    question=q["key"],
                    number=qno,
                    methods=results,
                    segmented=priors[row["id"], q["key"]],
                )
            index.close()
            if i % 8 == 7:
                print(kind, group, i + 1, flush=True)
    assert next(mapping, None) is None


def metrics(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["id"]].append(r["methods"])
    measures = {}
    for name in sorted({k for g in groups.values() for v in g for k in v}):
        cells = [[v[name] for v in records if name in v] for records in groups.values()]
        parts = [z for z in cells if z]
        values = list(chain.from_iterable(parts))
        keys = values[0].keys()
        totals = {k: sum(v[k] for v in values) for k in keys}
        measures[name] = dict(
            questions=len(values),
            papers=len(parts),
            total=totals,
            pooled={k: z / len(values) for k, z in totals.items()},
            macro={
                k: float(np.mean([np.mean([d[k] for d in part]) for part in parts]))
                for k in keys
            },
        )
    return measures


def pairs(rows, a, b):
    numbers = defaultdict(list)
    for v in rows:
        if a in v["methods"] and b in v["methods"]:
            numbers[v["id"]].append((v["methods"][a], v["methods"][b]))
    count = len(numbers)
    assert count > 0
    draw = np.random.Generator(np.random.PCG64(s.SEED)).integers(
        0, count, (10000, count)
    )
    scores = {}
    for key in previous.SCORES[:4] if b.endswith("/displaced") else previous.SCORES:
        changes = [
            [
                int(x[key]) - int(y[key]) if key == "valid" else x[key] - y[key]
                for x, y in vs
            ]
            for vs in numbers.values()
        ]
        paper = np.array(list(map(np.mean, changes)), dtype=np.float64)
        all_ = np.array(list(chain.from_iterable(changes)))
        scores[key] = dict(
            pairs=len(all_),
            papers=count,
            gains=int(sum(all_ > 0)),
            losses=int(sum(all_ < 0)),
            delta=float(paper.mean()),
            ci=np.quantile(paper[draw].mean(1), [0.025, 0.975]).tolist(),
        )
    return scores


def summary(rows, mode):
    cases = [dict(id=r["id"], **r["methods"][mode]) for r in rows]
    located = [v for v in cases if v["mapped"]]
    sites = {
        k: sum(any(a["sites"] for a in row["answers"][k]) for row in cases)
        for k in NAMES
    }
    matchers = Counter()
    for row in cases:
        for a in row["answers"]["lines"]:
            matchers.update(u["status"] for u in a["audit"])
    return dict(
        total=len(cases),
        located=len(located),
        located_papers=len({r["id"] for r in located}),
        geometry=dict(matchers),
        covered=sites,
        all=metrics(cases),
        when_located=metrics(located),
        paired={a + "-" + b: pairs(cases, a, b) for a, b in PAIR},
    )


def character(reports):
    arms = {}
    for name in NAMES:
        records = [r["methods"][name]["counts"] for r in reports if r["selected"]]
        values = sum((Counter(v) for v in records), Counter())
        arms[name] = dict(
            papers=len(records),
            counts=dict(values),
            fraction=values["edits"] / values["target"] if values["target"] else None,
            macro=float(np.mean([v.get("edits", 0) / v["target"] for v in records]))
            if records
            else None,
        )
    return arms


def decide(group):
    main = group["anchor"]
    arms = group["diagnostic"]
    tests = {k: y["hit5"]["ci"][0] > 0 for k, y in main["paired"].items()}
    tests.update(
        located=main["located_papers"] >= 24,
        characters=bool(arms["region"]["papers"])
        and arms["lines"]["fraction"] < arms["region"]["fraction"],
    )
    return dict(
        tests=tests,
        improved=all(
            tests[k]
            for k in ("lines-region", "lines-lines/displaced", "located", "characters")
        ),
        ranking=tests["lines-lines/bm25"],
        predictive=tests["predict-lines"],
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "anchors.py",
        s.R / "diagnostics.py",
        s.R / "seal.py",
        c.check(s.path("seal"), pin),
        c.check(sc.ARCHIVE, sc.SOURCE),
        c.check(BASIS, optics.TILES),
        c.check(previous.ORIGINAL, previous.PRIOR),
        sc.R / "grade.py",
        sc.R / "papers.py",
        ps.R / "grade.py",
        ps.R / "mapping.py",
    )
    review = checked(pin)
    files = {MAP: c.rows(s.W / MAP, mapped(review))}
    files[SAMPLE] = c.rows(s.W / SAMPLE, ledger(review, files[MAP], "diagnostic"))
    files[CREDIT] = c.rows(s.W / CREDIT, ledger(review, files[MAP], "credit"))
    lines = list(c.consume(s.W / SAMPLE, files[SAMPLE]))
    scores = list(c.consume(s.W / CREDIT, files[CREDIT]))
    groups = {}
    for group, n in zip(GROUPS, (148, 149), strict=True):
        diagnostic = character([r for r in lines if r["group"] == group])
        selected = [r for r in scores if r["group"] == group]
        assert len(selected) == n and len({r["id"] for r in selected}) == 44
        groups[group] = dict(
            diagnostic=diagnostic,
            **{mode: summary(selected, mode) for mode in MODES},
            segmented=metrics(
                [
                    dict(id=r["id"], methods=dict(segmented=r["segmented"]))
                    for r in selected
                ]
            )["segmented"],
        )
    s.finish(
        "result",
        t,
        b,
        files=files,
        source=pin,
        groups=groups,
        decision=decide(groups["new"]),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
