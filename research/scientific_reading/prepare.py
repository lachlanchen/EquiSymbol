"""Build a physical training table from text evidence addresses only."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import sys
from time import perf_counter

import numpy as np

from equisymbol import paper_index as model, visual_terms as visual
from radial.ilm.paper import BookInput
from . import study as s, papers
from .study import c

TABLE = "features.npz"
DESIGN = "30f4b3f586df2a25b5fb13fb568e916d29aee09dfa15a06b8cbd14171facee68"


def bindings():
    return [
        s.R / "prepare.py",
        s.R / "papers.py",
        s.FEATURES,
        s.INDEX,
        s.MODEL,
        s.R / "train.py",
        *c.SURFACE,
        "radial/stream_actions.py",
        "radial/ilm/paper.py",
        "tests/test_paper_index.py",
        c.check(s.A / "model.md", DESIGN),
    ]


def interests(sites, fields):
    counts = Counter(fields)
    if not sites or len(set(sites)) != len(sites) or set(sites) - set(fields):
        raise ValueError("Expected covered, distinct positive fields")
    return np.array(
        [1.0 / (counts[f] * len(sites)) if f in sites else 0.0 for f in fields],
        np.float32,
    )


def displacement(positive):
    """Next eligible question with a different set of accepted paragraph parents."""
    if not positive:
        return []
    return [
        next(
            (
                j
                for d in range(1, len(positive))
                if positive[j := (i + d) % len(positive)] != p
            ),
            i,
        )
        for i, p in enumerate(positive)
    ]


def build(articles):
    baseline = BookInput("trained")
    counters = Counter()
    order = sha256()
    all_p, queries, mass, contrast, bounds, features = [], [], [], [], [], []
    sections = 0
    for serial, article in enumerate(articles):
        if serial % 80 == 0:
            print(serial, len(queries), sections, flush=True)
        marks = {}

        def convert(text, review=False):
            ink = visual.paint(text)
            if review:
                control = baseline.stream(text).blind().visual
                assert visual.stamp(control) == visual.stamp(ink)
                counters["actual_comparisons"] += 1
            order.update(bytes.fromhex(visual.stamp(ink)))
            for g in ink.cells:
                marks.setdefault(visual.key(g), None)
            counters["marks"] += len(ink)
            return visual.measure(ink)

        labels = [f for f, _, _ in article["locations"]]
        docs = [
            convert(text, i == 0) for i, (_, _, text) in enumerate(article["locations"])
        ]
        counters["papers"] += 1
        counters["segments"] += len(docs)
        counters["max_distinct"] = max(len(marks), counters["max_distinct"])
        index = model.Index(labels, docs)
        keep = []
        for q in article["questions"]:
            counters["questions"] += 1
            if not q["sites"] or not 1 <= len(q["body"]) <= 256:
                counters["unavailable"] += 1
                continue
            keep.append(q)
        if not keep:
            continue
        counters["supervised_papers"] += 1
        positives = [set(q["sites"]) for q in keep]
        moved = displacement(positives)
        all_p.append(index.vectors)
        for j, (q, k) in enumerate(zip(keep, moved, strict=True)):
            v = convert(q["body"], j == 0)
            queries.append(model.sketch(v))
            bounds.append((sections, len(docs)))
            features.append(index.compare(v))
            mass.append(interests(positives[j], labels))
            contrast.append(interests(positives[k], labels))
            counters["available_swap" if j != k else "no_swap"] += 1
            counters["supervised_questions"] += 1
        sections += len(docs)
    data = dict(
        field=np.concatenate(all_p),
        question=np.stack(queries),
        pair=np.concatenate(features),
        target=np.concatenate(mass),
        other=np.concatenate(contrast),
        limits=np.asarray(bounds, dtype=np.int64),
    )
    validate(data)
    return data, dict(counters), order.hexdigest()


def validate(x):
    assert set(x) == {"field", "question", "pair", "target", "other", "limits"}
    assert all(np.isfinite(m).all() for m in x.values())
    assert x["field"].shape[1] == x["question"].shape[1] == model.DIM
    assert len(x["question"]) == len(x["limits"])
    assert x["limits"].shape[1] == 2 and (x["limits"][:, 1] > 0).all()
    assert (x["limits"][:, 0] >= 0).all() and (
        x["limits"].sum(1) <= len(x["field"])
    ).all()
    assert x["pair"].shape == (int(x["limits"][:, 1].sum()), len(model.NAMES))
    off = np.cumsum(x["limits"][:, 1]) - x["limits"][:, 1]
    for k in ("target", "other"):
        assert x[k].shape == (len(x["pair"]),) and (x[k] >= 0).all()
        assert np.allclose(np.add.reduceat(x[k], off), 1.0, rtol=1.0e-6)
    assert all(
        x[k].dtype == np.float32
        for k in ("field", "question", "pair", "target", "other")
    )


def main(roster):
    t, b = s.begin("prepare", *bindings(), s.path("roster"))
    d = s.read("roster", roster)
    start = perf_counter()
    x, stat, projection = build(s.rows(d, papers.path("train")))
    seconds = perf_counter() - start
    assert stat["questions"] == d["counts"]["train"]["questions"]
    files = {TABLE: c.install(s.W / TABLE, lambda f: np.savez(f, **x))}
    with np.load(s.W / TABLE, allow_pickle=False) as z:
        for k, v in x.items():
            assert np.array_equal(v, z[k])
    s.finish(
        "prepare",
        t,
        b,
        roster=roster,
        files=files,
        projection=projection,
        shapes={k: list(v.shape) for k, v in x.items()},
        counts=stat,
        names=model.NAMES,
        seconds=seconds,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
