"""Recount from publisher intervals and a line index, without calling the primary scorer."""

from collections import defaultdict
from bisect import bisect_right
import sys

import numpy as np
from . import study as s, seal
from .study import c


class Page:
    def __init__(self, areas):
        grouped = defaultdict(list)
        for i, (x, y, r, b) in enumerate(areas):
            grouped[y, b].append((x, r, i))
        self.top = []
        self.rows = []
        for (y, b), line in sorted(grouped.items()):
            assert line == sorted(line)
            self.top.append(y)
            self.rows.append((b, [l[0] for l in line], line))

    def __call__(self, box):
        x, y, r, b = box
        mx, my = (x + r) / 2, (y + b) / 2
        n = bisect_right(self.top, my) - 1
        if n < 0 or self.rows[n][0] <= my:
            return -1
        _, left, sites = self.rows[n]
        i = bisect_right(left, mx) - 1
        if i < 0 or sites[i][1] <= mx:
            return -1
        return sites[i][2]


def similarity(a, b):
    prev = [0] * (len(b) + 1)
    for current in a:
        nxt = [0]
        for i, t in enumerate(b):
            nxt.append(max(prev[i + 1], nxt[-1], prev[i] + int(t == current)))
        prev = nxt
    return 2 * prev[-1] / (len(a) + len(b))


def inspect(q, data, passage, layout, first):
    ok = data["complete"]
    expected = {s.normalize(e["text"]) for e in q["answers"]} - {""}
    if data["route"] == "ink":
        raw = s.normalize(data["text"] or "")
        return (
            int(ok and raw in expected),
            int(ok and raw == s.normalize(q["answers"][0]["text"])),
            max(similarity(raw, y) for y in expected),
            None,
        )
    normalized = lambda pos: not passage[pos].isspace()

    def clean(sites):
        return [i for i in sites if i < 0 or normalized(i)]

    if data["route"] == "navigate" and data["form"] in ("glyphs", "typed"):
        index = {tuple(box): i for i, box in enumerate(data["source"])}
        read = lambda box: index[tuple(box)]
    else:
        read = layout
    seen = set(clean(map(read, data["source"])))
    chosen = clean(map(read, data["boxes"])) if ok else []
    gold = [i for i in range(len(passage)) if normalized(i)]
    first_gold = [i for i in gold if first[0] <= i < first[1]]
    assert s.normalize("".join(passage[i] for i in first_gold)) == s.normalize(
        q["answers"][0]["text"]
    )
    valid = bool(
        chosen
        and -1 not in chosen
        and chosen == [i for i in gold if chosen[0] <= i <= chosen[-1]]
    )
    hits = valid and s.normalize("".join(passage[i] for i in chosen)) in expected
    # Enumerate all possible original substrings up to the longest acceptable spelling.
    longest = max(map(len, expected))

    def domains():
        for start in range(len(gold)):
            word = ""
            for j in range(start, min(len(gold), start + longest)):
                word += passage[gold[j]]
                if s.normalize(word) in expected:
                    yield gold[start : j + 1]

    refs = list(domains())
    assert first_gold in refs
    cover = any(set(site) <= seen for site in refs)
    support = (
        len(gold),
        len(seen - {-1}),
        len(first_gold),
        len(seen.intersection(first_gold)),
        int(cover),
    )
    return (
        int(hits),
        int(chosen == first_gold),
        max(similarity(chosen, y) for y in refs),
        support,
    )


def main(pin):
    t, b = s.begin("review", s.R / "review.py", s.path("result"), s.path("seal"))
    scored = s.read("result", pin)
    closed = s.read("seal", scored["seal"])
    compared, measured, data, pages, ledgers = seal.originals(closed["write"])
    publisher = {p["id"]: p for a in c.read(s.DEV)["data"] for p in a["paragraphs"]}
    keys = s.records(data, "answers.gz")
    by = {}
    index = {}
    for page, metadata in zip(pages, keys, strict=True):
        pid = metadata["id"]
        raw = publisher[pid]
        assert raw["context"] == page["passage"]
        for form, areas in metadata["areas"].items():
            index[pid, form] = Page(areas)
        for req in page["questions"]:
            q = next(qa for qa in raw["qas"] if qa["id"] == req["id"])
            assert req["q"] == q["question"]
            text = q["answers"][0]["text"]
            a = q["answers"][0]["answer_start"]
            end = a + len(text)
            assert raw["context"][a:end] == text
            by[req["id"]] = (pid, page["passage"], q, (a, end))
    ordered = {k: [] for k in scored["summary"]}
    finished = {}
    scores = {(o["arm"], o["question"]): o for o in s.records(scored, "grades.gz")}
    by_question = {}
    for route, run in ledgers.items():
        for product in s.records(run, route + ".gz"):
            name = route + "/" + product["form"]
            ident = product["question"]
            pid, text, q, spot = by[ident]
            assert pid == product["id"]
            h, f, f1, counts = inspect(
                q, product, text, index[pid, product["form"]], spot
            )
            saved = scores.pop((name, ident))
            assert (h, f) == (saved["hit"], saved["first"]) and abs(
                saved["ordered"] - f1
            ) < 1e-14
            if counts is not None:
                assert counts == tuple(
                    saved[k]
                    for k in ("cells", "visible", "first_marks", "present", "support")
                )
            ordered[name].append((pid, h, f, f1))
            if name.startswith("navigate/"):
                by_question[name, ident] = (
                    product["interval"],
                    product["files"].get("answer.eqg"),
                    product["stop"],
                )
    assert not scores
    paired = {}
    for arm, entries in ordered.items():
        part = scored["summary"][arm]
        assert abs(sum(x[-1] for x in entries) / len(entries) - part["f1"]) < 1e-14
        values = np.array([x[1] for x in entries]).reshape(-1, 2)
        pairs = values.min(axis=1)
        paired[arm] = pairs
        assert (
            int(values.sum()) == part["hit"] and int(pairs.sum()) == part["hit_pairs"]
        )
        finished[arm] = part["hit_pairs"]
    n = len(pages)
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    weights = np.array(
        [np.bincount(r, minlength=n) for r in rng.integers(0, n, size=(10000, n))]
    )
    for key, report in scored["paired"].items():
        lhs, rhs = key.split(" - ")
        arr = paired[lhs] - paired[rhs]
        assert np.allclose(
            np.percentile((weights @ arr) / n, [2.5, 97.5]),
            report["interval"],
            atol=1e-14,
            rtol=0,
        )
    same = None
    if "navigate/typed" in ordered:
        same = sum(
            by_question["navigate/typed", i] == by_question["navigate/glyphs", i]
            for i in by
        )
    s.done(
        "review",
        t,
        b,
        result=pin,
        verified=True,
        questions=len(by),
        articles=n,
        outputs=sum(map(len, ordered.values())),
        pairs=finished,
        intervals=len(scored["paired"]),
        identical_typed_glyph=same,
        decision=scored["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
