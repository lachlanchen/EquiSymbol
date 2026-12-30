"""Independent interval, rank, word and character-center recount. No inference."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import chain
import math
import re
import string
import sys
import unicodedata

import numpy as np
import orjson

from . import emit, inputs, study as s, grade as g
from .study import c
from research.scientific_reading import papers


def normalized(x):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", x).casefold())


def verify_map(raw, meta, planes, regions):
    assert c.digest(raw) == meta["phrase"]
    if raw.startswith("FLOAT SELECTED"):
        assert meta["status"] == "figure"
        return [], []
    phrase = normalized(raw)
    assert len(phrase) == meta["length"]
    if len(phrase) < 20:
        assert meta["status"] == "short"
        return [], []
    seen = []
    pattern = re.compile("(?=" + re.escape(phrase) + ")")
    for page in planes:
        for v in pattern.finditer(page["normalized"]):
            seen.append((page["number"], v.start()))
    if len(seen) != 1:
        assert meta["status"] == ("ambiguous" if seen else "absent")
        return [], []
    no, a = seen[0]
    assert (meta["page"], meta["start"]) == seen[0]
    pts = [v for v in planes[no - 1]["centers"][a : a + len(phrase)] if v is not None]
    assert (
        len(pts) == meta["mapped"]
        and sha256(orjson.dumps(pts)).hexdigest() == meta["position_digest"]
    )
    assert meta["status"] == (
        "coordinates" if len(pts) < 0.9 * len(phrase) else "located"
    )
    if meta["status"] == "coordinates":
        return [], []
    centers = np.asarray(pts) / 1024
    valid = [
        (i, t["rectangle"])
        for i, t in enumerate(regions)
        if t["page"] == no and t["error"] is None
    ]
    matches = []
    for i, rect in valid:
        inside = np.logical_and(centers >= rect[:2], centers < rect[2:]).all(axis=1)
        if np.count_nonzero(inside) >= (len(pts) + 1) // 2:
            matches.append(i)
    return [no], matches


def answer(a):
    if a.get("unanswerable"):
        return "unanswerable"
    if a.get("yes_no") is not None:
        return ("no", "yes")[int(a["yes_no"])]
    if a.get("extractive_spans"):
        return " ".join(a["extractive_spans"])
    return a.get("free_form_answer") or ""


def split(sent):
    return [
        x
        for x in "".join(c for c in sent.lower() if c not in string.punctuation).split()
        if x not in {"the", "a", "an"}
    ]


def agree(x, y):
    if not x or not x.strip() or not y.strip():
        return 0, 0.0
    x, y = split(x), split(y)
    eq = int(x == y)
    if not x or not y:
        return eq, float(eq)
    a, b = Counter(x), Counter(y)
    return eq, 2 * sum(min(n, b[k]) for k, n in a.items()) / (len(x) + len(y))


def verify_row(row, ref, doc, qs, planes, tally):
    i = row["index"]
    assert row["question"] == c.digest(ref["question_id"]) == qs[i]["key"]
    assert row["available"] == (doc["error"] is None)
    answer_sets = []
    for r, m in zip(ref["answers"], row["annotation"], strict=True):
        sites = set()
        pages = set()
        for raw, info in zip(
            filter(bool, r["answer"]["evidence"]), m["audit"], strict=True
        ):
            a, b = verify_map(raw, info, planes, doc["regions"])
            tally[info["status"]] += 1
            pages.update(a)
            sites.update(b)
        assert sorted(pages) == m["pages"] and sorted(sites) == m["sites"]
        answer_sets.append((answer(r["answer"]), pages, sites))
    eligible = [
        j
        for j in (*range(i + 1, len(qs)), *range(i))
        if papers.clean(qs[i]["body"]) != papers.clean(qs[j]["body"])
    ]
    assert row["donor"] == (eligible[0] if eligible else None)
    assert row["mapped"] == any(bool(p) for _, p, k in answer_sets)
    assert row["reachable"] == any(bool(k) for _, p, k in answer_sets)
    assert set(row["methods"]) == (
        {"match", "bm25", "exchanged"} if eligible else {"match", "bm25"}
    )
    for name, numbers in row["methods"].items():
        arm, j = ("match", row["donor"]) if name == "exchanged" else (name, i)
        record = doc["requests"][j] if doc["requests"] else {}
        resp = record.get("arms", {}).get(arm, {})
        items = resp.get("order", [])
        fields = [
            r["location"]
            for r in sorted(items, key=lambda x: (-x["score"], x["location"]))
        ]
        pages = []
        for field in fields:
            no = doc["regions"][field]["page"]
            if no not in pages:
                pages.append(no)
        for k in (1, 5):
            assert numbers[f"page{k}"] == int(
                any(obj.intersection(pages[:k]) for _, obj, _ in answer_sets)
            )
            assert numbers[f"hit{k}"] == int(
                any(obj.intersection(fields[:k]) for _, _, obj in answer_sets)
            )
        if name == "exchanged":
            continue
        reply = resp.get("packet", {}).get("reply")
        text = reply["proposed"]["text"] if reply else ""
        assert numbers["valid"] == bool(text and text.strip())
        for pref in ["", "joint_"]:
            gains = [
                agree(text, y)
                for y, _, where in answer_sets
                if not pref or (fields and fields[0] in where)
            ]
            for j, metric in enumerate(("exact", "f1")):
                assert numbers[pref + metric] == max((v[j] for v in gains), default=0)


def group_report(report, rows):
    assert report["questions"] == len(rows) and report["papers"] == len(
        {x["id"] for x in rows}
    )
    for k, stats in report["methods"].items():
        by = defaultdict(list)
        for x in rows:
            obj = x.get("segmented") if k == "segmented" else x["methods"].get(k)
            if obj:
                by[x["id"]].append(obj)
        assert stats["papers"] == len(by)
        for m in stats["total"]:
            total = math.fsum(x[m] for x in chain.from_iterable(by.values()))
            assert math.isclose(total, stats["total"][m], abs_tol=1e-11)
            assert math.isclose(
                total / stats["questions"], stats["pooled"][m], abs_tol=1e-14
            )
            val = math.fsum(
                math.fsum(v[m] for v in seq) / len(seq) for seq in by.values()
            ) / len(by)
            assert math.isclose(val, stats["macro"][m], abs_tol=1e-14)


def intervals(report, rows):
    maximum = 0.0
    n = 0
    for k, measures in report.items():
        grouped = defaultdict(list)
        for row in rows:
            if k in row["methods"]:
                grouped[row["id"]].append(row["methods"])
        if not grouped:
            assert measures == {}
            continue
        count = len(grouped)
        rng = np.random.Generator(np.random.PCG64(30270108))
        draws = rng.choice(count, size=(10000, count), replace=True)
        weights = np.asarray([np.bincount(v, minlength=count) for v in draws]) / count
        for metric, entry in measures.items():
            delta = []
            labels = []
            for subset in grouped.values():
                numbers = [v["match"][metric] - v[k][metric] for v in subset]
                labels.extend(numbers)
                delta.append(math.fsum(numbers) / len(numbers))
            assert entry["gains"] == sum(v > 0 for v in labels)
            assert entry["losses"] == sum(v < 0 for v in labels)
            assert entry["pairs"] == len(labels) and entry["papers"] == count
            values = np.array(delta)
            interval = np.percentile(weights @ values, [2.5, 97.5])
            maximum = max(
                maximum,
                abs(values.mean() - entry["delta"]),
                float(np.max(np.abs(interval - entry["ci"]))),
            )
            n += 1
    assert maximum < 1e-12
    return n, maximum


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "verify.py",
        s.R / "grade.py",
        s.R / "inputs.py",
        s.R / "emit.py",
        c.check(s.path("result"), pin),
    )
    report = s.read("result", pin)
    run = g.checked(report["seal"])
    assert report["seed"] == 30270108
    raw = papers.original("dev")[1]
    prior = {
        (x["id"], x["prompt"]): x["arms"]["match"]
        for x in c.consume(g.ORIGINAL, g.PRIOR)
    }
    records = list(s.rows(report, g.GRADES))
    tally = Counter()
    count = 0
    for (meta, file, qs), doc, layout in zip(
        inputs.records(run["downloads"]),
        s.rows(run, emit.NAME),
        s.rows(report, g.MAP),
        strict=True,
    ):
        assert meta["id"] == doc["id"] == layout["id"]
        if file and not doc["error"]:
            assert all(
                v["number"] == j + 1 and len(v["centers"]) == len(v["normalized"])
                for j, v in enumerate(layout["planes"])
            )
        for i, r in enumerate(raw[meta["arxiv"]]["qas"]):
            row = records[count]
            assert row["id"] == meta["id"] and row["index"] == i
            saved = prior[row["id"], row["question"]]
            assert all(saved[k] == v for k, v in row["segmented"].items())
            verify_row(row, r, doc, qs, layout["planes"], tally)
            count += 1
    assert len(records) == count == 148
    assert dict(tally) == report["counts"]
    for k, r in report["reports"].items():
        group_report(r, [x for x in records if k == "all" or x[k]])
    n, diff = intervals(report["paired"], records)
    qualified = all(
        len({x["id"] for x in records if x[k]}) >= 24 for k in ("mapped", "available")
    )
    improved = qualified and all(
        report["paired"][k].get("hit5", {}).get("ci", [0])[0] > 0
        for k in ("bm25", "exchanged")
    )
    assert report["decision"] == dict(qualified=qualified, improved=improved)
    size = sum(x.stat().st_size for x in s.W.rglob("*") if x.is_file())
    assert size < 8 << 30
    s.finish(
        "check",
        t,
        b,
        verified=True,
        result=pin,
        items=count,
        raw_statements=sum(tally.values()),
        intervals=n,
        largest_difference=diff,
        decision=report["decision"],
        study_bytes=size,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
