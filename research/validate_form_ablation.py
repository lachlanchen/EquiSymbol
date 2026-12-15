"""Tabulate the held visual-order experiment using the frozen binary decisions.

This independently reduces all cohorts, retaining joint question, glyph, stop and position errors.
It uses no private signs in its output. It can run on just the published public ledger.
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import gzip
from hashlib import sha256
import numpy as np

HOME = Path("evidence/stream-v1/ancient/chronicle")
PRIVATE = Path(".local/stream-v1/ancient/chronicle")
CHOICES = ("independent", "constrained", "local", "joint", "fixed")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def success(j):
    return bool(j["position"] and j["heading"] and j["order"] and j["delivery"] and j["stop"])


def check(rows, public=True):
    for row in rows:
        for j in row["arms"].values():
            assert j["whole"] == success(j), row["rank"]
            assert not (j["order"] and not j["stop"])
            assert not (j["heading"] and j["rejected"])
        if public:
            assert row["split"] not in ("legacy", "direct")


def by(rows, key):
    table = defaultdict(list)
    for r in rows:
        table[r[key]].append(r)
    return table


def tally(rows, signed, kind):
    assert len(rows) == signed["n"]
    for arm in CHOICES:
        z = signed["arms"][arm]
        measures = [r["arms"][arm] for r in rows]
        for measure in (
            "stop",
            "position",
            "order",
            "delivery",
            "whole",
            "heading",
            "same_ink",
            "rejected",
            "empty",
            "fast",
            "drawings",
        ):
            assert sum(int(v[measure] or 0) for v in measures) == z[measure], (kind, arm, measure)


def table(rows, expected):
    groups = by(rows, "family")
    assert len(groups) == expected["families"] and len(rows) == expected["n"]
    arms = tuple(expected["rates"])

    def y(r, a):
        return r["old"] if a == "earlier" else success(r["arms"][a])

    frequencies = np.array(
        [[sum(y(row, a) for row in groups[f]) / len(groups[f]) for f in sorted(groups)] for a in arms]
    )
    rng = np.random.Generator(np.random.PCG64(813472))
    sample = rng.integers(len(groups), size=(10000, len(groups)))
    found = {}
    for arm, values in zip(arms, frequencies):
        assert abs(float(values.mean()) - expected["rates"][arm]) < 1e-12
        if arm == "joint":
            continue
        gap = frequencies[arms.index("joint")] - values
        ci = np.percentile(gap[sample].mean(axis=1), [2.5, 97.5])
        prior = expected["joint_minus"][arm]
        assert abs(gap.mean() - prior["delta"]) < 1e-12 and np.allclose(
            ci, prior["ci"], rtol=0, atol=1e-12
        )
        found[arm] = [float(gap.mean()), *ci.tolist()]
    return found


def paired(items, switch, report):
    out = {}
    for lang, sub in by(items, "lang").items():
        if lang == "bare":
            continue
        r = report["language"][lang]
        switch_by_base = {q["base"]: q for q in switch}
        parallel = {q["id"]: q for q in sub}
        p = [q for q in sub if q["kind"] == "pair"]
        results = {}
        for method in CHOICES:
            counter = Counter()
            for v in p:
                i = v["id"]
                j = i.replace("-pair", "-reverse")
                seq = [v, parallel[j], switch_by_base[i], switch_by_base[j]]
                assert len(set(q["id"] for q in seq)) == 4
                pattern = "".join("1" if success(q["arms"][method]) else "0" for q in seq)
                counter[pattern] += 1
            results[method] = dict(counter)
            assert counter["1111"] == r["four_way"][method]
            assert sum(x for k, x in counter.items() if k.startswith("11")) == r["both_orders"][method]
            assert (
                sum(
                    success(v["arms"][method]) and success(switch_by_base[v["id"]]["arms"][method])
                    for v in sub
                )
                == r["both_subjects"][method]
            )
        out[lang] = results
    return out


def run(pin, with_archive=False):
    if not __debug__:
        raise RuntimeError("Assertions required")
    file = HOME / "result.json"
    assert digest(file) == pin
    release = json.loads(file.read_bytes())
    report = release["report"]
    assert digest(HOME / "freeze.json") == release["freeze"]
    link = HOME / "address_scores.jsonl.gz"
    assert digest(link) == release["public"]
    rows = [json.loads(line) for line in gzip.open(link)]
    check(rows)
    n = len(rows)
    if with_archive:
        source = PRIVATE / "individual.jsonl.gz"
        assert digest(source) == release["private"]
        full = [json.loads(line) for line in gzip.open(source)]
        check(full, False)
        assert (
            len(full) == release["n"]
            and [r for r in full if r["split"] not in ("legacy", "direct")] == rows
        )
        rows = full
    batches = defaultdict(list)
    for row in rows:
        batches["/".join(row[f] for f in ("split", "face", "view"))].append(row)
    assert len(batches) == len(report) - (0 if with_archive else 2)
    pairs = 0
    signals = {}
    for key, group in batches.items():
        measured = report[key]
        tally(group, measured, key)
        if "family" in measured:
            signed = table(group, measured["family"])
            pairs += len(signed)
        for lang, unit in by(group, "lang").items():
            m = measured["language"][lang]
            tally(unit, m, key)
            if "family" in m:
                contrasts = table(unit, m["family"])
                pairs += len(contrasts)
                if key == "page/serif/original" and lang != "bare":
                    signals[lang] = contrasts
        if group[0]["interventions"]:
            for name in CHOICES:
                sums = sum((Counter(x["interventions"][name]) for x in group), Counter())
                assert dict(sums) == measured["edits"][name]
    k = "page/serif/original"
    outcomes = paired(batches[k], batches["switch/serif/original"], report[k])
    usable = all(
        report[k]["language"][lang]["family"]["rates"]["joint"] > 0.8 and contrasts["fixed"][1] > 0
        for lang, contrasts in signals.items()
    )
    novel = batches["absent/serif/original"]
    errors = sum(not item["arms"]["joint"]["rejected"] for item in novel)
    assert (usable and errors * 20 <= len(novel)) == release["decision"]["primary"]
    assert all(cs["independent"][1] > 0 for cs in signals.values()) == release["decision"]["joint_gain"]
    return dict(
        signed=pin,
        code=digest(Path(__file__)),
        public=n,
        archive=len(rows) - n,
        arms=len(rows) * len(CHOICES),
        intervals=pairs,
        groups=len(batches),
        primary=signals,
        crossed=outcomes,
        unknown_errors=errors,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pin")
    p.add_argument("--archive", action="store_true")
    args = p.parse_args()
    print(json.dumps(run(args.pin, args.archive), sort_keys=True, indent=2))
