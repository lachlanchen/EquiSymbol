"""Reconstruct interval credits and resample documents from the sealed local ledgers."""

from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import gzip
import json

import numpy as np

HOME = Path("evidence/stream-v1/page-encoder/intervals/")
LOCAL = Path(".local/stream-v1/page-encoder/intervals/")
ARMS = ("vote", "off", "teach", "together", "shift", "pages")
KEYS = ARMS + tuple(k + "-erased" for k in ARMS)
MATCHES = list(combinations(ARMS, 2))


def blob(p):
    with p.open("rb") as f:
        h = sha256()
        while b := f.read(2**20):
            h.update(b)
        return h.hexdigest()


def get(p, sig, compressed=False):
    assert blob(p) == sig
    if not compressed:
        return json.loads(p.read_bytes())
    with gzip.open(p) as f:
        return [json.loads(first) for first in f]


def receive(g, site, pair):
    assert all(g[k] == v for k, v in site.items())
    r = {k: site.get(k) for k in ("doc", "section", "identity", "paragraph", "p", "q", "language")}
    r["stratum"] = g.get("strict")
    intervals = list(site["sites"])
    goals = [set(range(a, b)) for a, b, _ in intervals]
    r["mask"] = set.union(*goals)
    for pred, view, tag in zip(pair, ("intact", "erased"), ("same", "erased"), strict=True):
        assert (
            pred["section"] == r["section"] and pred["index"] == site["index"] and pred["view"] == view
        )
        for arm in ARMS:
            m = pred["arms"][arm]
            a, b = m["left"], m["right"]
            ink = m["picture"]
            cells = set(range(a, b))
            iou = max(len(cells & s) / len(cells | s) for s in goals)
            left = any(a == min(s) for s in goals)
            right = any(b == max(s) + 1 for s in goals)
            extra = any(cells >= s for s in goals)
            exact = cells in goals
            v = dict(
                exact=exact,
                pixel=ink in [z[-1] for z in intervals],
                left=left,
                right=right,
                both_missing=(not left and not right),
                excess=(extra and not exact),
                excess_both=(extra and not left and not right),
                iou=iou,
                length=len(cells),
                address=[a, b],
                ink=ink,
            )
            assert v == g[tag][arm]
            r[arm + ("-erased" if tag == "erased" else "")] = v
    return r


def compare(t, groups, values, control):
    keys = list(values)
    ids = {k: i for i, k in enumerate(dict.fromkeys(groups))}
    n = len(ids)
    ix = np.array([ids[k] for k in groups])
    sums = np.array([np.bincount(ix, weights=values[k]) for k in keys], dtype=np.int64)
    sizes = np.bincount(ix)
    samples = np.empty((len(keys), 10000))
    gen = np.random.default_rng(834821)
    for start in range(0, 10000, 50):
        pick = gen.integers(0, n, (50, n))
        samples[:, start : start + 50] = sums[:, pick].sum(-1) / sizes[pick].sum(-1)
    dist = {k: v for k, v in zip(keys, samples, strict=True)}
    for a, b in MATCHES + ([(k, k + "-erased") for k in ARMS] if control else []):
        label = a + " minus " + b
        dist[label] = dist[a] - dist[b]
        diff = values[a] - values[b]
        values[label] = diff
        if control:
            e = t["contrasts"][label]
            assert e["gains"] == int((diff == 1).sum()) and e["losses"] == int((diff == -1).sum())
    assert set(t["intervals"]) == set(dist)
    for k, draws in dist.items():
        reserved = t["intervals"][k]
        yield max(
            abs(values[k].mean() - reserved["mean"]),
            *abs(np.percentile(draws, [2.5, 97.5]) - np.asarray(reserved["ci"])),
        )


def joint(rows, corpus, expected):
    table = {}
    for key in KEYS:
        a = np.array([int(first[key]["exact"]) for first, _ in rows])
        b = np.array([int(r[key]["exact"]) for _, r in rows])
        table[key] = a * b
        if corpus == "bilingual":
            table[key + " en_only"] = a * (1 - b)
            table[key + " zh_only"] = b * (1 - a)
            obs = dict(
                en=int(a.sum()),
                zh=int(b.sum()),
                both=int((a * b).sum()),
                en_only=int((a > b).sum()),
                zh_only=int((a < b).sum()),
                neither=int(((a | b) == 0).sum()),
            )
        else:
            table[key + " repeated"] = np.array(
                [int(first[key]["address"] == r[key]["address"]) for first, r in rows]
            )
            obs = dict(
                both=int((a * b).sum()),
                same_address=int(table[key + " repeated"].sum()),
                same_ink=sum(first[key]["ink"] == r[key]["ink"] for first, r in rows),
            )
        assert expected["counts"][key] == obs
    assert all(first["doc"] == r["doc"] for first, r in rows)
    return compare(expected, [first["doc"] for first, _ in rows], table, False)


def main():
    assert __debug__
    prior = get(HOME / "result.json", "ed3e4135aca6078dc1974509d4d583977c88c3ef738d016c162f70a08b9edabb")
    assert prior["seed"] == 834821 and prior["reps"] == 10000
    report = get(HOME / "verification.json", prior["verification"])
    release = get(HOME / "freeze.json", prior["freeze"])
    predictions = get(LOCAL / "predictions/answers.jsonl.gz", release["files"]["answers.jsonl.gz"], True)
    grades = get(LOCAL / "grades.jsonl.gz", prior["private"], True)
    sites = get(LOCAL / "verified-sites.gz", report["private"], True)
    assert len(predictions) == 2 * len(sites) == 2 * len(grades) == 8604
    panels = defaultdict(list)
    for i, (row, site) in enumerate(zip(grades, sites, strict=True)):
        point = receive(row, site, predictions[2 * i : 2 * i + 2])
        kind = point["section"]
        if kind == "baidu":
            if not panels["document"]:
                panels["document"].append(point)
            panels["all_paragraphs"].append(point)
            panels["clean" if point["stratum"] else "flagged"].append(point)
        else:
            panels["mlqa_" + point["language"] if kind == "extra" else "xquad_" + kind].append(point)
    del predictions, grades
    assert set(panels) == set(prior["views"])
    diffs = []
    for tag, points in panels.items():
        spec = prior["views"][tag]
        assert spec["n"] == len(points)
        scores = {}
        for k in KEYS:
            vals = [v[k] for v in points]
            scores[k] = np.array([int(x["exact"]) for x in vals])
            for stat, value in spec["counts"][k].items():
                if stat.startswith("mean_"):
                    assert abs(value - sum(r[stat[5:]] for r in vals) / len(vals)) < 1e-12
                else:
                    assert value == sum(r[stat] for r in vals)
        diffs.extend(compare(spec, [p["doc"] for p in points], scores, True))
    en, zh = panels["xquad_en"], panels["xquad_zh"]
    linked = {v["identity"]: v for v in zh}
    pairs = [(v, linked[v["identity"]]) for v in en]
    assert len(pairs) == 850
    diffs.extend(joint(pairs, "bilingual", prior["parallel"]))
    for lang, ls in (("en", en), ("zh", zh)):
        buckets = defaultdict(list)
        for x in ls:
            buckets[tuple(x["paragraph"])].append(x)
        pairs = []
        for qs in buckets.values():
            pair = next(
                (
                    (x, y)
                    for x, y in combinations(qs, 2)
                    if x["q"] != y["q"] and x["mask"].isdisjoint(y["mask"])
                ),
                None,
            )
            if pair:
                pairs.append(pair)
        diffs.extend(joint(pairs, "switches", prior["switches"][lang]))
    assert max(diffs) < 1e-12
    totals = dict(
        checker=blob(Path(__file__)),
        result=blob(HOME / "result.json"),
        output_grades=51624,
        intervals=len(diffs),
        maximum_discrepancy=max(diffs),
        panels=len(panels),
        language_pairs=850,
    )
    with (HOME / "statistics.json").open("x") as dest:
        print(json.dumps(totals, indent=2), file=dest)
    print(totals)


if __name__ == "__main__":
    main()
