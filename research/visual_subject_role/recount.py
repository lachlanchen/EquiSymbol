"""Reopen the original blinding ledgers. Recount primary scores without the reducer."""

import sys
from pathlib import Path
from collections import Counter, defaultdict
import math
import numpy as np
from scipy.special import logsumexp
from . import seal, source, study as s, result as g
from .study import c


def inspect(fd, r, p, cols):
    a = p["log"]
    fd.seek(a["offset"])
    n = a["count"]
    x = fd.read(12 * n - 8)
    assert c.digest(x) == a["digest"]
    v = np.frombuffer(x, dtype="<f4", count=n).astype("double")
    sites = [
        cols * (int(np.float32(y)) // 8) + int(np.float32(x)) // 8
        for x, y in r["centres"]
    ]
    target = sites[r["target"]]
    right = r["text"][r["positions"][r["target"]]]
    assert r["title"] == right
    out = p["name"]
    if out is not None:
        assert p["stop"] == "identified" and p["point"]["match"]["title"] == out
    b = v == v.max()
    centred = logsumexp(v - v[target])
    return dict(
        right=right == out,
        mode=bool(b[target] and b.sum() == 1),
        nll=float(centred),
        gap=float(v[sites[0]] - v[sites[-1]]),
    )


def cells(rec, panel, rows):
    input_docs = {
        doc["id"]: (doc, (photo.width + 31) // 32 * 4)
        for doc, _, photo in seal.e.records(panel)
    }
    raw = {r["id"]: r for r in seal.observations(rec)}
    assert len(raw) == len(input_docs) == len(rows)
    notes = g.history()
    tables = defaultdict(dict)
    truth = "references.jsonl.gz"
    inner = c.consume(source.FRAMES / truth, panel["files"][truth])
    largest = 0.0
    with (seal.e.TRACES / seal.e.FILES[2]).open("rb") as fd:
        for ref, row in zip(inner, rows, strict=True):
            doc = raw.pop(ref["id"])
            q, cols = input_docs[doc["id"]]
            assert all(row[k] == v for k, v in ref.items())
            assert doc["png"] == row["png"] == q["png"]
            part = ref["part"]
            roles = {}
            for arm, p in doc["arms"].items():
                value = inspect(fd, ref, p, cols)
                expected = row["results"][arm]
                assert all(expected[k] == value[k] for k in ("right", "mode"))
                largest = max(largest, abs(expected["nll"] - value["nll"]))
                if part == "cross":
                    assert expected["d"] == value["gap"]
                roles[arm] = value
            if part == "natural":
                han = [letter for letter in ref["text"] if g.HAN.fullmatch(letter)]
                is_first = han[0] == ref["title"]
                is_last = han[-1] == ref["title"]
                assert ref["nonfirst"] != is_first
                group = ("natural", ref["title"], ref["group"])
                flags = dict(first=is_first, last=is_last)
                j = int(ref["serif"])
            elif part == "cross":
                group = ("cross_" + ref["lang"], ref["group"], None)
                title = ref["text"][ref["positions"][int(not ref["target"])]]
                flags = dict(reversed=doc["arms"]["group"]["name"] == title)
                j = ref["target"] * 2 + int(ref["swap"])
            else:
                assert part == "retain"
                group = ("retain", ref["group"], ref["id"])
                previous = notes.pop(ref["png"])
                flags = {
                    k + "_full": previous["arms"][k]["name"] == ref["title"]
                    for k in ("previous", "joint")
                }
                j = 0
            assert j not in tables[group]
            tables[group][j] = (roles, flags)
    assert not raw and not notes and largest < 1e-10
    return tables, largest


def proofs(quad, stats):
    # Independently factor the arranged two by two table with a Walsh matrix.
    M = np.array([[1, 1], [1, -1]], dtype=float)
    d = np.array([r["gap"] for r in quad]).reshape(2, 2)
    cues = M @ d @ M / 4
    assert np.allclose(M @ cues @ M, d, rtol=1e-10, atol=1e-10)
    margin = float(min(np.min(d[0]), -np.max(d[1])))
    penalty = max(
        abs(cues[0, 0] + sign * cues[0, 1]) - sign * cues[1, 1] for sign in (1, -1)
    )
    assert math.isclose(
        float(cues[1, 0]) - penalty, margin, abs_tol=1e-10, rel_tol=1e-10
    )
    L = float(logsumexp([q["nll"] for q in quad]) - math.log(4))
    modal = all(q["mode"] for q in quad)
    titles = all(q["right"] for q in quad)
    hits = dict(
        certified=L < math.log(1.25) - 1e-10,
        positive_role=cues[1, 0] > 0,
        all_modes=modal,
        all_pairwise=margin > 0,
    )
    for k, ok in hits.items():
        if ok:
            stats[k]["n"] += 1
            stats[k]["all_titles"] += int(titles)
            stats[k]["strict_modes"] += int(modal)


def paired(rows, original):
    bins = defaultdict(list)
    for key, cell in rows:
        bins[key].append(cell)
    order = sorted(bins)
    assert len(order) == original["groups"] and len(rows) == original["n"]
    assert {str(k): v for k, v in Counter(map(len, bins.values())).items()} == original[
        "size_counts"
    ]
    names = sorted(rows[0][1])
    assert {name: sum(unit[name] for _, unit in rows) for name in names} == original[
        "success"
    ]
    # Each draw is a new vector of cluster multiplicities. The original reducer
    # expands selected rows and divides each endpoint before subtracting.
    values = np.array(
        [[sum(v[n] for v in bins[k]) for n in names] for k in order], dtype=np.int64
    )
    rng = np.random.default_rng(s.SEED)
    draw = rng.integers(len(order), size=(10000, len(order)))
    counts = np.stack([np.bincount(r, minlength=len(order)) for r in draw])
    denom = counts @ np.array([len(bins[k]) for k in order])
    outcomes = counts @ values
    diff = 0.0
    intervals = {}
    for tag, item in original["comparisons"].items():
        u, v = tag.split("_minus_")
        a, b = names.index(u), names.index(v)
        paired = [int(z[u]) - int(z[v]) for _, z in rows]
        assert (len(paired), paired.count(1), paired.count(-1)) == (
            item["n"],
            item["gain"],
            item["loss"],
        )
        q = (outcomes[:, a] - outcomes[:, b]) / denom
        vals = np.quantile(q, [0.025, 0.975])
        drift = [
            sum(paired) / len(paired) - item["delta"],
            vals[0] - item["lo"],
            vals[1] - item["hi"],
        ]
        diff = max(diff, *map(abs, drift))
        intervals[tag] = vals.tolist()
    assert diff < 1.0e-12
    return diff, intervals


def main(pin):
    t = s.begin("recount")
    result, b = s.read("result", pin)
    rec, panel, h = seal.opened(result["seal"])
    assert h.items() <= b.items()
    b.update(s.bind(Path(__file__).relative_to(Path.cwd())))
    rows = list(c.consume(g.SUMMARY, result["private"]))
    tables, err = cells(rec, panel, rows)
    pairs = defaultdict(list)
    proofs_seen = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for (name, cluster, _), items in tables.items():
        repeats = 1 if name == "retain" else 2 if name == "natural" else 4
        assert sorted(items) == list(range(repeats))
        obs = [items[i][0] for i in range(repeats)]
        score = {h: all(r[h]["right"] for r in obs) for h in s.READERS}
        score.update(
            {k: all(flags[k] for _, flags in items.values()) for k in items[0][1]}
        )
        pairs[name].append((cluster, score))
        if repeats == 4:
            for arm in s.READERS:
                proofs([r[arm] for r in obs], proofs_seen[name[-2:]][arm])
    for lang, methods in result["relationships"].items():
        for arm, z in methods.items():
            for key, vals in z["conditional"].items():
                assert Counter(vals) == proofs_seen[lang][arm][key]
            assert z["all_titles"] == sum(v[arm] for k, v in pairs["cross_" + lang])
    drifts = []
    checked = 0
    proceed = True
    extra = {"global_minus_local": True, "group_minus_global": True}
    expected_keys = {"retain", "natural", "cross_zh", "cross_en"}
    assert expected_keys == set(pairs) == set(result["panels"])
    for part, records in pairs.items():
        d, intervals = paired(records, result["panels"][part])
        drifts.append(d)
        checked += len(intervals)
        bound = -0.02 if part == "retain" else 0.0
        is_pair = part[:5] == "cross"
        ok = all(
            intervals["group_minus_" + k][0] > bound
            for k in (
                ["point", "previous", "reversed"] if is_pair else ["point", "previous"]
            )
        )
        proceed = proceed and ok
        for k in extra:
            extra[k] = extra[k] and (
                intervals[k][0] > 0 if is_pair else intervals[k][1] >= 0
            )
    assert result["decision"]["promote"] == proceed
    assert result["decision"]["claims"] == extra
    s.publish(
        "recount",
        t,
        b,
        result=pin,
        private=result["private"],
        verified=True,
        observations=len(rows) * len(s.READERS),
        intervals=checked,
        max_interval_error=max(drifts),
        max_score_error=err,
        sets={k: len(v) for k, v in pairs.items()},
        crossed=len(pairs["cross_zh"] + pairs["cross_en"]) * len(s.READERS),
        promote=proceed,
        claims=extra,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
