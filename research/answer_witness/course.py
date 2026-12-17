"""Separate lexical exposure from same-page learning, without changing the images."""

from __future__ import annotations
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import sys

import numpy as np

from research.visual_support import course as old, train as prior
from research.stream_exam_kit import load_rows
from research.stream_legend import sha, read
from research.glyph_law.inputs import bounds, receipt

HERE = Path("research/answer_witness")
HOME = Path(".local/stream-v1/answer-witness")
OUT = Path("evidence/stream-v1/answer-witness")
RULE = "2d33f6a60230e790eb4c3dc732fc4c6dc567c7330d22838f2de5cbb9025ee124"
COURSE = "ec536d6a1e0e1f75cf5962f110a54f780efc61fa05eba2a9dc04df20a1410126"
PAST = "7a0718f622e8369251a08e3571dc0a2dbb4cf8ad7f1221da7b46c4106ee4bfe9"
BASE = old.BASE
BOUND = old.BOUND
pin = old.pin
codes = old.codes
paths = old.paths
project = old.project
sources = old.sources
SEED = 20270110
PLAN = HOME / "pairs.npz"
SUMMARY = OUT / "course.json"
EPOCHS = 4
REQUESTS = (24576, 8192)


class Cycle:
    def __init__(self, values, rng):
        if not values:
            raise ValueError("Require at least one eligible question per group")
        self.values = values
        self.rng = rng
        self.pool = []

    def draw(self, n):
        while len(self.pool) < n:
            self.pool.extend(self.rng.permutation(self.values).tolist())
        rows = self.pool[:n]
        del self.pool[:n]
        return rows


def match(positive, negative, pages, length):
    """Maximum number of same-passage pairs. Preserve sampled multiplicities."""
    if len(positive) != len(negative):
        raise ValueError("Same number of present and absent questions required")
    pool = defaultdict(list)
    for j in negative:
        pool[pages[j]].append(j)
    matched = []
    remain = []
    for i in positive:
        hits = pool.get(pages[i])
        if hits:
            matched.append((i, hits.pop(), 1))
        else:
            remain.append(i)
    unused = [j for values in pool.values() for j in values]
    partners = list(
        zip(sorted(remain, key=length.__getitem__), sorted(unused, key=length.__getitem__), strict=True)
    )
    assert all(pages[i] != pages[j] for i, j in partners)
    return matched + [(i, j, 0) for i, j in partners]


def generate(eligible, lang, absent, pages, length, requests=REQUESTS, epochs=EPOCHS):
    rng = np.random.Generator(np.random.PCG64(SEED))
    groups = {
        (k, side): Cycle(np.flatnonzero(eligible & (lang == k) & (absent == side)).tolist(), rng)
        for k in range(2)
        for side in (0, 1)
    }
    all_batches = []
    records = []
    for epoch in range(epochs):
        entries = []
        stats = {}
        for language, quota in enumerate(requests):
            p, n = [groups[language, side].draw(quota) for side in (0, 1)]
            pairs = match(p, n, pages, length)
            assert Counter(x[0] for x in pairs) == Counter(p) and Counter(
                x[1] for x in pairs
            ) == Counter(n)
            assert sum(t for _, _, t in pairs) == sum(
                (Counter(pages[i] for i in p) & Counter(pages[j] for j in n)).values()
            )
            stats[("en", "zh")[language]] = dict(
                pairs=quota,
                shared=sum(z for _, _, z in pairs),
                distinct_positive=len(set(p)),
                distinct_negative=len(set(n)),
            )
            entries.extend(pairs)
        rng.shuffle(entries)
        entries.sort(key=lambda a: max(length[a[0]], length[a[1]]))
        ordered = np.asarray(entries, dtype="<i4").reshape(-1, 16, 3)
        rng.shuffle(ordered)
        all_batches.append(ordered)
        records.append(stats)
    x = np.stack(all_batches)
    idx = x[:, :, :, :2].flatten()
    assert eligible[idx].all() and not absent[idx[0::2]].any() and absent[idx[1::2]].all()
    assert (lang[idx[0::2]] == lang[idx[1::2]]).all()
    return x, dict(
        epochs=records,
        appearances=len(idx),
        distinct=len(np.unique(idx)),
        schedule=sha256(x.tobytes()).hexdigest(),
    )


def bindings():
    pin(OUT / "protocol.md", RULE)
    old.dataset(COURSE)
    prior.authenticated(PAST)
    return dict(rule=RULE, course=COURSE, reader=BOUND, prior=PAST, seed=SEED, program=sha(__file__))


def course():
    b = bindings()
    prior_data = read(paths.POPULATION)
    questions = {
        old.fingerprint(r["question"])
        for r in load_rows(paths.COURSE / "rows.jsonl.gz", prior_data["private"]["rows.jsonl.gz"])
    }
    items = list(project.rows("train", read(sources.OUT)))
    assert len(items) == old.SIZES["train"]
    lang = np.asarray([sources.LANG.index(r["language"]) for r in items])
    absent = np.asarray([r["absent"] for r in items], bool)
    pages = [old.fingerprint(r["passage"]) for r in items]
    length = [len(r["passage"]) + len(r["question"]) for r in items]
    keep = np.asarray([old.fingerprint(r["question"]) not in questions for r in items])
    lost = Counter(
        str(r["language"]) + ("_absent" if r["absent"] else "_present") + "_question"
        for r, ok in zip(items, keep, strict=True)
        if not ok
    )
    before = read(old.SUMMARY)["splits"]["train"]["exact_field_overlap"]
    assert lost == {k: v for k, v in before.items() if k.endswith("_question")}
    counts, arrays = {}, {}
    for label, allowed in (("broad", np.ones(len(items), bool)), ("unseen", keep)):
        arrays[label], counts[label] = generate(allowed, lang, absent, pages, length)
        counts[label]["eligible"] = {
            str(key) + ("_absent" if neg else "_present"): int(
                (allowed & (lang == j) & (absent == neg)).sum()
            )
            for j, key in enumerate(sources.LANG)
            for neg in (False, True)
        }
    return dict(bindings=b, excluded=dict(lost), counts=counts), arrays


def authenticated(key):
    pin(SUMMARY, key)
    item = read(SUMMARY)
    assert item["bindings"] == bindings() and sha(PLAN) == item["pairs"]
    with np.load(PLAN, allow_pickle=False) as f:
        rows = {k: f[k] for k in ("broad", "unseen")}
    assert all(
        x.shape == (4, 2048, 16, 3) and sha256(x.tobytes()).hexdigest() == item["counts"][k]["schedule"]
        for k, x in rows.items()
    )
    return rows


def main(rule):
    cg = bounds(8, False)
    start = perf_counter()
    assert rule == RULE and not SUMMARY.exists() and not PLAN.exists()
    body, arrays = course()
    HOME.mkdir(parents=True, exist_ok=True)
    with PLAN.open("xb") as f:
        np.savez(f, **arrays)
    body.update(pairs=sha(PLAN), cost=receipt(cg, start))
    paths.save(SUMMARY, body)
    print("terminal", sha(SUMMARY), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
