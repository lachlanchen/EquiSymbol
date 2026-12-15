"""A second calculation from frozen intervals, images, references and times.
No fitting, score recomputation, access to model weights or answer selection.
"""

from collections import defaultdict, Counter
from itertools import combinations
from pathlib import Path
from time import perf_counter
import sys

import numpy as np

from research.stream_exam_kit import load_rows
from research.stream_legend import read, sha, write
from research.emit_stream_inline import cpu, receipt

PUBLIC = Path("evidence/stream-v1/page-encoder/scroll")
PRIVATE = Path(".local/stream-v1/page-encoder/scroll")
ARMS = ["prefix", "confidence", "raw", "mean", "aligned", "global"]
PINS = {k: PUBLIC / (k + ".json") for k in ["freeze", "audit", "result", "cpu", "cuda"]}
DEST = PUBLIC / "recount.json"


def raw(files):
    rows = load_rows(PRIVATE / "answers/rows.gz", files["freeze"]["files"]["rows.gz"])
    refs = load_rows(PRIVATE / "verified.gz", files["audit"]["labels"])
    seen = {}
    for a, r in zip(rows, refs, strict=True):
        lang, unit, v, c = key = tuple(a[k] for k in ("lang", "index", "view", "condition"))
        assert key not in seen and key == tuple(r[k] for k in ("lang", "index", "view", "condition"))
        q, n = a["sizes"]
        positions = {(i, j): ink for i, j, ink in r["all_widths"]}
        width = [(i, j) for i, j in positions if j - i <= 96]
        p0 = r["offset"]
        p1 = p0 + r["paragraph_cells"]
        y = dict(
            doc=r["doc"],
            passage=r["paragraph"],
            legal=width,
            question=q,
            page=n,
            source=[p0, p1],
            answers={},
        )
        for k, b in a["arms"].items():
            i, j = b["left"], b["right"]
            assert k in ARMS and 0 <= i < j <= n and j - i <= 96 and b["stop"] == "edge"
            actual = b["picture"]
            y["answers"][k] = dict(
                hit=[i, j],
                exact=positions.get((i, j)) == actual,
                ink=actual in positions.values(),
                paragraph=p0 <= i and j <= p1,
                after=i >= 960 - q,
                high=i >= 1024,
            )
        seen[key] = y
    assert len(seen) == 9520
    records = []
    for z in load_rows(PRIVATE / "marks.gz", files["result"]["ledger"]):
        key = tuple(z[k] for k in ("lang", "index", "view"))
        for c in ("intact", "erased"):
            one = seen.pop((*key, c))
            assert sorted(one["legal"]) == sorted(set(map(tuple, z["legal"])))
            assert one["doc"] == z["doc"] and one["passage"] == z["passage"]
            for k, v in one["answers"].items():
                assert all(z[c][k][h] == x for h, x in v.items())
                assert z[c][k]["other"] == (v["ink"] and not v["paragraph"])
            assert z["long"] == (one["page"] + one["question"] > 960)
            assert z["beyond"] == bool(
                z["legal"] and min(j for i, j in z["legal"]) > 960 - one["question"]
            )
            assert z["high"] == bool(z["legal"] and min(i for i, j in z["legal"]) >= 1024)
        records.append(z)
    assert not seen and len(records) == 4760
    return records


def check_intervals(docs, flags, target):
    # Unlike the matrix-count implementation, sample an ordered list of
    # article vectors, then add them directly for each replicate.
    ids = list(dict.fromkeys(docs))
    labels = list(flags)
    group = np.array([[i for i, d in enumerate(docs) if d == a] for a in ids], dtype=object)
    by_id = np.array([[len(idx)] + [sum(flags[k][i] for i in idx) for k in labels] for idx in group])
    rng = np.random.Generator(np.random.PCG64(834822))
    values = np.concatenate(
        [by_id[rng.choice(len(ids), size=(200, len(ids)))].sum(axis=1) for _ in range(50)]
    )
    all_counts = by_id.sum(0)[None, :]
    obs = np.vstack([all_counts, values])
    columns = {label: obs[:, j + 1] for j, label in enumerate(labels)}
    for key, old in target.items():
        a, _, b = key.partition(" minus ")
        vals = (columns[a] - columns[b] if b else columns[a]) / obs[:, 0]
        assert np.isclose(vals[0], old["delta"], rtol=0, atol=2e-15)
        assert np.allclose(np.percentile(vals[1:], [2.5, 97.5]), old["ci"], rtol=0, atol=2e-15)
    return len(target)


def trouble(rows, name):
    # Mutually exclusive. Count a good answer at *any* eligible occurrence.
    totals = Counter()
    for r in rows:
        b = r["intact"][name]
        i, j = b["hit"]
        if not r["legal"]:
            why = "target_too_wide_or_missing"
        elif b["exact"]:
            why = "exact"
        elif not b["paragraph"]:
            why = "outside_original_paragraph"
        elif any(a == i or z == j for a, z in r["legal"]):
            why = "one_correct_boundary"
        elif any(max(i, a) < min(j, z) for a, z in r["legal"]):
            why = "overlap_only"
        else:
            why = "right_paragraph_no_overlap"
        totals[why] += 1
    assert sum(totals.values()) == len(rows)
    return totals


def scores(records, doc):
    count = 0
    errors = {}
    for key, panel in doc["panels"].items():
        lang, scope, *subset = key.split("_")
        rows = [
            row
            for row in records
            if row["lang"] == lang and row["view"] == scope and (not subset or row[subset[0]])
        ]
        assert len(rows) == panel["n"]
        if not rows:
            continue
        if not subset:
            errors[key] = {k: trouble(rows, k) for k in ARMS}
        data = {}
        docs = [r["doc"] for r in rows]
        for k in ARMS:
            data[k] = [r["intact"][k]["exact"] for r in rows]
            data[k + "-erased"] = [r["erased"][k]["exact"] for r in rows]
            for tag, v in panel["counts"][k].items():
                if tag == "erased":
                    n = sum(data[k + "-erased"])
                elif tag == "changed":
                    n = sum(r["intact"][k]["hit"] != r["erased"][k]["hit"] for r in rows)
                else:
                    n = sum(r["intact"][k][tag] for r in rows)
                assert n == v
        for tag, v in data.items():
            p = sum(x and not y for x, y in zip(data["aligned"], v, strict=True))
            q = sum(not x and y for x, y in zip(data["aligned"], v, strict=True))
            assert panel["aligned"][tag] == {"gain": p, "loss": q, "common": sum(v) - q}
        count += check_intervals(docs, data, panel["intervals"])
        if subset:
            continue
        original = defaultdict(list)
        for r in rows:
            if r["legal"]:
                original[r["doc"], r["passage"]].append(r)
        pairs = []
        for admitted in original.values():

            def good(a, b):
                return not any(max(i, h) < min(j, k) for i, j in a["legal"] for h, k in b["legal"])

            pair = next(((x, y) for x, y in combinations(admitted, 2) if good(x, y)), None)
            if pair:
                pairs.append(pair)
        vals = {}
        paired = doc["questions"][key]
        assert paired["n"] == len(pairs)
        for k in ARMS:
            vals[k] = [x["intact"][k]["exact"] and y["intact"][k]["exact"] for x, y in pairs]
            assert sum(vals[k]) == paired["counts"][k]["both"]
            for c, name in (("erased", "erased_same"), ("intact", "repeated")):
                assert (
                    sum(x[c][k]["hit"] == y[c][k]["hit"] for x, y in pairs) == paired["counts"][k][name]
                )
        count += check_intervals([x["doc"] for x, y in pairs], vals, paired["intervals"])
    for scope, joint in doc["bilingual"].items():
        a = [r for r in records if r["lang"] == "en" and r["view"] == scope]
        b = {r["id"]: r for r in records if r["lang"] == "zh" and r["view"] == scope}
        assert len(a) == len(b) == 1190 and all(r["doc"] == b[r["id"]]["doc"] for r in a)
        vals = {}
        for k in ARMS:
            left = [r["intact"][k]["exact"] for r in a]
            right = [b[r["id"]]["intact"][k]["exact"] for r in a]
            vals[k] = [x and y for x, y in zip(left, right, strict=True)]
            both = sum(vals[k])
            assert joint["counts"][k] == dict(both=both, en=sum(left) - both, zh=sum(right) - both)
        count += check_intervals([r["doc"] for r in a], vals, joint["intervals"])
    return count, errors


def bench(table, hardware):
    times = list(load_rows(PRIVATE / (hardware + ".gz"), table["private"]))
    assert len(times) == 768
    for k, v in table["timing"].items():
        for name, sub in v.items():
            packet = [r for r in times if (k == "both" or r["lang"] == k) and r["arm"] == name]
            assert len(packet) == sub["all_calls"] == sub["ink"] == sub["address"]
            assert all(r["ink"] and r["address"] for r in packet)
            total = [sum(r["ns"] for r in packet if r["iteration"] == i) for i in range(1, 4)]
            assert (
                total == sub["sweeps"] and sorted(total)[1] / (len(packet) // 4) / 1e6 == sub["mean_ms"]
            )
    return len(times)


def main(hashes):
    cg = cpu()
    start = perf_counter()
    if DEST.exists() or not __debug__:
        raise FileExistsError(DEST)
    seals = dict(zip(PINS, hashes, strict=True))
    assert all(sha(f) == seals[name] for name, f in PINS.items())
    files = {name: read(f) for name, f in PINS.items()}
    doc = files["result"]
    assert (
        doc["release"] == seals["freeze"] and doc["readback"] == seals["audit"] and doc["seed"] == 834822
    )
    examples = raw(files)
    total, what = scores(examples, doc)
    timing = {h: bench(files[h], h) for h in ("cpu", "cuda")}
    write(
        DEST,
        dict(
            files=seals,
            method=sha(Path(__file__)),
            queries=len(examples),
            replies=57120,
            intervals=total,
            calls=timing,
            breakdown=what,
            cost=receipt(cg, start),
        ),
    )
    print(sha(DEST), total, timing)


if __name__ == "__main__":
    main(sys.argv[1:])
