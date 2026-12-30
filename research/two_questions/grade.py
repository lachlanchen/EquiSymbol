"""Grade the original independent lookups after all delivered glyphs are sealed."""

from collections import defaultdict, Counter
import sys

import numpy as np
from research.answer_transfer import verify
from research.reading_confirmation import grade as prior
from research.stream_exam_kit import load_rows
from . import study as s, seal, emit, reserve, registered
from .study import c
from .reserve import FACES, NAMES

OLD = ("installed", "reader", "qwen")
MODES = (*emit.RUNS, *emit.CHANNELS)
KEYS = (*MODES, *OLD)
FILES = (
    *seal.FILES,
    s.path("seal"),
    s.R / "grade.py",
    s.R / "registered.py",
    s.A / "join.md",
    c.check(registered.roster.OUT, registered.SOURCE),
    c.BASE / "reading-confirmation/result.json",
    "research/reading_confirmation/grade.py",
    "research/stream_exam_kit.py",
    "research/answer_transfer/verify.py",
)
RESULTS = "grades.gz"
GROUPS = (*NAMES, "en", "zh", "all")
BUCKETS = ("[0,.5)", "[.5,.8)", "[.8,.95)", "[.95,1]")


def entered(pin):
    doc = s.read("seal", pin)
    base = s.read("source", doc["source"])
    docs = reserve.sources(base)
    rows = list(s.rows(doc, seal.ROWS))
    assert len(rows) == doc["answers"] == 5632 * len(doc["runs"])
    for arm, sha in doc["runs"].items():
        run = s.read(arm, sha)
        assert run["source"] == doc["source"]
        for name in run["files"]:
            s.file(run, name)
    return doc, docs, rows


def official(docs):
    # Use the exact response ledger from before this experiment.
    record = c.read(c.BASE / "reading-confirmation/result.json", s.EARLIER)
    scores = list(load_rows(prior.LEDGER, record["ledger"]))
    targets = registered.targets(docs)
    refs = {r["id"]: r for r in targets}
    assert len(refs) == len(targets) == len(docs) == len(scores) == 256
    old = {}
    for i, (d, row) in enumerate(zip(docs, scores, strict=True)):
        k = d["key"]
        assert d["id"] == row["id"] and refs[d["id"]]["key"] == row["key"] == k
        for name in OLD:
            for v in FACES:
                for j, r in enumerate(row["scores"][name + "-" + v]):
                    assert j == r["slot"]
                    hit = bool(r["exact" if name == "qwen" else "spelling"])
                    obs = dict(spelling=hit)
                    if name != "qwen":
                        obs.update(
                            location=bool(r["exact"]), joint=bool(r["both_criteria"])
                        )
                        assert obs["joint"] == (obs["spelling"] and obs["location"])
                    old[i, j, v, name] = obs
    assert len(old) == len(scores) * 12
    for k in NAMES:
        for v in FACES:
            for name in OLD:
                total = sum(
                    val["spelling"]
                    for (i, j, face, model), val in old.items()
                    if docs[i]["key"] == k and face == v and name == model
                )
                field = name + "-" + v + (":exact" if name == "qwen" else ":spelling")
                assert (
                    abs(
                        record["stats"]["collections"][k]["rates"][field]["value"]
                        - total / 128
                    )
                    < 1e-12
                )
    return refs, old


def remove(text):
    return "".join(text.split())


def geometry(size, layout):
    # Independent foreground index, with a direct image-union check.
    cache = {}
    mapped = verify.ink_index(size, layout)
    center = np.array([cell.center for cell in layout])

    def sites(boxes):
        key = tuple(map(tuple, boxes))
        if key not in cache:
            ink = verify.crop_coverage(size, layout, boxes)
            assert ink == mapped(boxes)
            inside = np.zeros(len(layout), dtype=bool)
            x, y = center.T
            for a, b, p, q in boxes:
                inside |= (a <= x) & (x < p) & (b <= y) & (y < q)
            cache[key] = (set(ink), set(map(int, np.flatnonzero(inside))))
        return cache[key]

    return sites


def score(r, passage, targets, visible, positions):
    spelling = False
    loc = center = False
    if r["available"]:
        choices = {remove(passage[a:b]) for a, b in targets}
        assert all(choices)
        spelling = remove(r["text"]) in choices
    out = dict(
        spelling=spelling, failed=r["failed"], available=r["available"], role=r["role"]
    )
    if not r["failed"]:
        out["p"] = r["probability"]
        out["previous"] = r["previous"]
    if r["mode"] == "displaced":
        return out
    if r["role"] == "quote":
        if r["face"] == "digital":
            a, b = r["span"]
            loc = any(a == l0 and b == r0 for l0, r0 in targets)
            center = loc
        else:
            ink, seen = positions(r["evidence"])

            def equal(have):
                return bool(have & visible) and any(
                    (have & visible) == (set(range(a, b)) & visible) for a, b in targets
                )

            loc, center = equal(ink), equal(seen)
    out.update(location=loc, center=center, joint=loc and spelling)
    return out


def cells(docs, rows, nets):
    bank = emit.font_bank()
    by = defaultdict(list)
    for r in rows:
        by[r["i"]].append(r)
    refs, baseline = official(docs)
    out = []
    for i, doc in enumerate(docs):
        title = doc["id"]
        passage = doc["passage"]
        visible = {j for j, ch in enumerate(passage) if not ch.isspace()}
        layout = {}
        for v in FACES:
            page, mapping = bank[doc["key"][:2], v].print(passage)
            assert c.digest(prior.r.old.encode(page, "clean")) == doc["media"][v]
            assert {p for p, cell in enumerate(mapping) if cell.visible} == visible
            layout[v] = geometry(page.size, mapping)
        for r in by[i]:
            v, j, k = r["face"], r["slot"], r["mode"]
            assert (
                r["uid"] == title
                and r["collection"] == doc["key"]
                and r["network"] in nets
            )
            obs = score(r, passage, refs[title]["targets"][j], visible, layout.get(v))
            out.append(dict(i=i, j=j, face=v, network=r["network"], mode=k, **obs))
        for j in range(2):
            for name in OLD:
                for v in FACES:
                    out.append(
                        dict(
                            i=i,
                            j=j,
                            face=v,
                            network="prior",
                            mode=name,
                            **baseline[i, j, v, name],
                        )
                    )
    return out


def grade_table(cells, net):
    data = {}
    states = {}
    for a in cells:
        if a["network"] in (net, "prior"):
            k = a["mode"]
            if k not in data:
                fields = ["spelling"]
                if k not in ("displaced", "qwen"):
                    fields.extend(("location", "joint"))
                    if k not in OLD:
                        fields.append("center")
                data[k] = {name: np.zeros((256, 2, 2), np.int8) for name in fields}
                states[k] = np.zeros((256, 2, 2), np.int8)
            for v in range(2) if a["face"] == "digital" else [FACES.index(a["face"])]:
                idx = a["i"], v, a["j"]
                states[k][idx] += 1
                for name, t in data[k].items():
                    t[idx] = a[name]
    assert sorted(data) == sorted(KEYS) and all(
        np.all(mask == 1) for mask in states.values()
    )
    return data


def counts(x):
    return dict(
        articles=len(x),
        both=int(x.all(axis=(1, 2)).sum()),
        per_view=dict(zip(FACES, x.sum(axis=(0, 2)).tolist())),
        per_question=int(x.all(axis=1).sum()),
        paired=dict(zip(FACES, x.all(axis=2).sum(axis=0).tolist())),
    )


def contrast(x, y, sample):
    def interval(u):
        sampled = u[sample].mean(axis=1)
        return dict(
            value=float(u.mean()), ci=np.percentile(sampled, [2.5, 97.5]).tolist()
        )

    change = x - y
    both = x.all(axis=(1, 2)).astype(int) - y.all(axis=(1, 2))
    return dict(
        all=interval(change.mean(axis=(1, 2))),
        both=interval(both),
        gains=int((change == 1).sum()),
        losses=int((change == -1).sum()),
        gain_docs=int((both > 0).sum()),
        loss_docs=int((both < 0).sum()),
    )


def calibration(items):
    bins = {k: Counter() for k in BUCKETS}
    for r in items:
        if not r["failed"]:
            b = BUCKETS[sum(r["p"] >= v for v in [0.5, 0.8, 0.95])]
            bins[b].update(n=1, exact=int(r["spelling"]), score=float(r["p"]))
    return {
        k: dict(
            n=v["n"],
            correct=v["exact"],
            rate=v["exact"] / v["n"] if v["n"] else None,
            score=v["score"] / v["n"] if v["n"] else None,
        )
        for k, v in bins.items()
    }


def stats(cells, net, docs):
    data = grade_table(cells, net)
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    idx = {k: np.array([i for i, q in enumerate(docs) if q["key"] == k]) for k in NAMES}
    draw = {k: rng.integers(0, 64, size=(10000, 64)) for k in NAMES}
    tables = {}
    for group in GROUPS:
        labels = [k for k in NAMES if k.startswith(group) or group == "all"]
        indices = np.concatenate([idx[k] for k in labels])
        sample = np.concatenate(
            [draw[k] + 64 * j for j, k in enumerate(labels)], axis=1
        )
        totals = {
            k: {metric: counts(z[indices]) for metric, z in maps.items()}
            for k, maps in data.items()
        }
        effect = {
            k: contrast(
                data["initial"]["spelling"][indices],
                data[k]["spelling"][indices],
                sample,
            )
            for k in KEYS
            if k != "initial"
        }
        ids = set(indices)
        observed = [r for r in cells if r["network"] == net and r["i"] in ids]
        details = {}
        for k in MODES:
            samples = [r for r in observed if r["mode"] == k]
            details[k] = dict(
                calls=len(samples),
                failed=sum(r["failed"] for r in samples),
                replied=sum(r["available"] for r in samples),
                used_history=sum(bool(r.get("previous")) for r in samples),
                actions=dict(Counter(r["role"] for r in samples)),
                confidence=calibration(samples),
            )
        tables[group] = dict(totals=totals, contrast=effect, usage=details)
    decision = {}
    for lang in ("en", "zh"):
        d = tables[lang]["contrast"]
        decision[lang] = dict(
            ahead=all(d[k]["both"]["ci"][0] > 0 for k in (*OLD, "displaced")),
            separate=d["history"]["both"]["ci"][0] > 0,
        )
    languages = ("en", "zh") if net == "bilingual" else ("en",)
    return dict(
        tables=tables,
        by_language=decision,
        ahead=all(decision[lang]["ahead"] for lang in languages),
        separate=all(decision[lang]["separate"] for lang in languages),
    )


def main(pin):
    now, b = s.begin("result", *FILES)
    evidence, docs, rows = entered(pin)
    arms = evidence["runs"]
    scores = cells(docs, rows, arms)
    tests = {k: stats(scores, k, docs) for k in arms}
    files = {RESULTS: c.rows(s.W / RESULTS, scores)}
    assert list(s.rows(dict(files=files), RESULTS)) == scores
    s.finish(
        "result",
        now,
        b,
        seal=pin,
        files=files,
        answers=len(rows),
        draws=10000,
        seed=s.SEED,
        transport=evidence["transport"],
        arms=tests,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
