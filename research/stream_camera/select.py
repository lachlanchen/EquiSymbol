"""Cohort selection reads questions, never their labels."""

from collections import Counter
from hashlib import sha256
import gc
import sys

from research.two_questions import reserve as screen, study as study0
from research.reading_windows import build, study as training
from research.turn_memory import census
from . import origin, study as s
from .study import c

COLLECTIONS = tuple(origin.PINS)
SOURCES = "sources.jsonl.gz"
DIGEST = {
    "wiki": "1d50a0ca4cdab88d038b52ea8a2d0510af6038d7f41a0a256b9659237769d0ee",
    "reddit": "b4ac346dbf1816fdec80fdcf91d06a4b754fa51e47960fa8614a94f37ea42a4b",
}


def preserve(t):
    return "".join(" " if x.isspace() else x for x in t)


def paths():
    return [
        s.R / "origin.py",
        s.R / "select.py",
        *[
            c.check(origin.ROOT / name, DIGEST[key])
            for key, (name, *_) in origin.PINS.items()
        ],
        study0.R / "study.py",
        study0.R / "reserve.py",
        training.R / "build.py",
        training.R / "study.py",
        c.check(training.path("course"), study0.COURSE),
        census.s.R / "study.py",
        census.s.R / "census.py",
        c.check(census.s.path("census"), study0.CENSUS),
    ]


def eligible(stats):
    for label in COLLECTIONS:
        raw = origin.original(label)
        for i, item in enumerate(raw):
            for j, p in enumerate(item["paragraphs"]):
                log = stats[label]
                log["sections"] += 1
                text = preserve(p["context"])
                a = p["qas"][:2]
                prompts = [preserve(e["question"]) for e in a]
                normals = {screen.norm(q) for q in prompts}
                if (
                    not screen.norm(text)
                    or len(text) > 1200
                    or len(normals) != 2
                    or "" in normals
                    or any(len(q) > 240 for q in prompts)
                ):
                    log["input_limits"] += 1
                    continue
                key = f"single-look/1/{label}/{i}/{j}"
                yield dict(
                    corpus=label,
                    document=i,
                    paragraph=j,
                    rank=c.digest(key),
                    id=c.digest(text),
                    cluster=f"wiki-{i}" if label == "wiki" else f"reddit-{i}-{j}",
                    passage=text,
                    questions=prompts,
                    identifiers=[c.digest(e["id"]) for e in a],
                )


def exclusions(candidates):
    coqa = census.s.read("census", study0.CENSUS)
    root = screen.overlap(
        candidates, (r["story"] for r in census.s.rows(coqa, census.FIT))
    )
    base = training.read("course", study0.COURSE)
    items, counts = build.filtered()
    assert counts == base["unavailable"]
    train = items["train"]
    ids = sha256()
    for r in train:
        ids.update(r["id"].encode())
    assert ids.hexdigest() == base["source_order"]["train"] and len(train) == 162549
    joint = screen.overlap(candidates, (r["passage"] for r in train))
    del items, train
    gc.collect()
    return dict(root=root, joint=joint)


def sample(candidates, reject, stats):
    selected = []
    documents = set()
    questions = set()
    topics = Counter()
    for label in COLLECTIONS:
        ordered = sorted(
            (r["rank"], r["document"], r["paragraph"], i, r)
            for i, r in enumerate(candidates)
            if r["corpus"] == label
        )
        log = stats[label]
        for h, _, __, idx, v in ordered:
            excluded = False
            for k, (_, equal, slice_) in reject.items():
                log[k + "_same"] += idx in equal
                log[k + "_part"] += idx in slice_
                excluded |= idx in equal or idx in slice_
            if excluded:
                log["training"] += 1
                continue
            topic = v["cluster"]
            if (label == "wiki" and topics[topic] >= 2) or (
                label == "reddit" and log["selected"] >= 96
            ):
                log["after_quota"] += 1
                continue
            cur = screen.norm(v["passage"])
            sent = {screen.norm(q) for q in v["questions"]}
            if cur in documents or sent & questions:
                log["duplicate"] += 1
                continue
            documents.add(cur)
            questions |= sent
            topics[topic] += 1
            selected.append(dict(v, ordinal=len(selected)))
            log["selected"] += 1
        log["clusters"] = len({r["cluster"] for r in selected if r["corpus"] == label})
    for i, row in enumerate(selected):
        j = (i + 1) % len(selected)
        while j != i and (
            selected[j]["corpus"] != row["corpus"]
            or selected[j]["cluster"] == row["cluster"]
        ):
            j = (j + 1) % len(selected)
        if i == j:
            raise ValueError("Too few documents for the intervention")
        row["partner"] = j
    return selected


def main(pin):
    assert pin == s.PLAN
    t, b = s.begin("source", *paths())
    assert s.W == origin.ROOT
    stats = {key: Counter() for key in COLLECTIONS}
    pool = list(eligible(stats))
    print("eligible", len(pool), flush=True)
    reject = exclusions(pool)
    selected = sample(pool, reject, stats)
    assert len({e for r in selected for e in r["identifiers"]}) == len(selected) * 2
    assert len({r["id"] for r in selected}) == len(selected)
    addresses = [
        {k: x for k, x in r.items() if k not in ("passage", "questions")}
        | dict(prompts=list(map(c.digest, r["questions"])))
        for r in selected
    ]
    files = {SOURCES: c.rows(s.W / SOURCES, selected)}
    assert list(c.consume(s.W / SOURCES, files[SOURCES])) == selected
    s.finish(
        "source",
        t,
        b,
        cases=addresses,
        files=files,
        stats=stats,
        training_documents={k: a[0] for k, a in reject.items()},
        pages=len(selected),
        questions=2 * len(selected),
    )


if __name__ == "__main__":
    main(sys.argv[1])
