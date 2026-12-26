"""Reverse-direction optimal scores, physical witnesses, exact replies and uncertainty."""

from collections import Counter
from math import log2
import sys

import numpy as np

from research.page_search import grade as old, recount as truth
from research.page_centering import grade as baseline
from research.visual_dialogue import common as c
from . import study as s, seal, grade, rank


def reverse_pass(q, docs, occ, visual, limit, use_visual):
    """Suffix tableau with an independent floating evaluation of rounded log2."""
    n = len(docs)
    cost = [0] + [round(1024 * log2(n / f)) for f in range(1, n + 1)]
    mat = np.zeros((1 + len(q), n), dtype=np.int64)
    for i in range(len(q) - 1, -1, -1):
        v = mat[i]
        v[:] = mat[i + 1]
        for j in range(i + 1, min(len(q), i + limit) + 1):
            found = occ.get(q[i:j])
            if not found:
                continue
            price = min(4, j - i) * cost[len(found)]
            for d in found:
                v[d] = max(v[d], price + mat[j, d])
    if use_visual:
        mat[0] += [4 * cost[1 + sum(b > a for b in visual)] for a in visual]
    return mat[0].tolist()


def verify(q, docs, occ, visual, mode, value):
    limit = 1 if mode == "single" else 8
    use = mode != "note"
    if mode == "reverse":
        q = q[::-1]
    scores = reverse_pass(q, docs, occ, visual, limit, use)
    assert scores == value["scores"]
    i = sorted(
        range(len(scores)), key=lambda d: (-scores[d], -visual[d] if use else 0, d)
    )[0]
    assert i == value["winner"]
    gap = scores[i] - max(s for j, s in enumerate(scores) if j != i)
    n = len(docs)
    assert gap == value["margin"] and value["stable"] == (
        gap > 8 * round(1024 * log2(n))
    )
    z = (
        4 * round(1024 * log2(n / (1 + sum(b > visual[i] for b in visual))))
        if use
        else 0
    )
    stop = 0
    for left, r, pos, count, mass in value["spans"]:
        assert stop <= left < r <= min(len(q), left + limit)
        word = q[left:r]
        assert docs[i][pos : pos + len(word)] == word
        assert occ[word][i] == pos and len(occ[word]) == count
        assert mass == min(r - left, 4) * round(1024 * log2(n / count))
        z += mass
        stop = r
    assert z == scores[i]
    return i


def paths(record, rows, earlier):
    assert record["baseline"] == s.PANEL
    keys = rank.items(s.read("channels", record["channels"]))
    wins = {}
    for lib in s.FAMILIES:
        ids = sorted(i for i, j in rows if j == 0 and rows[i, j]["library"] == lib)
        docs = [keys[i, -1]["keys"] for i in ids]
        occ = {}
        for d, line in enumerate(docs):
            for j in range(len(line), 0, -1):
                for b in range(max(0, j - 8), j):
                    occ.setdefault(line[b:j], {})[d] = b
        assert len(occ) == record["measurements"][lib]["types"]
        for j, i in enumerate(ids):
            for idx in (0, 1):
                k = i, idx
                line = rows[k]
                assert line["index"] == j
                assert line["question"] == keys[k]["packet"]
                old_line = earlier[k]
                query = keys[k]["keys"]
                visual = old_line["adjusted"]["scores"]
                wins[k] = {
                    mode: verify(query, docs, occ, visual, mode, item)
                    for mode, item in line["votes"].items()
                }
                wins[k].update(
                    adjusted=old_line["adjusted"]["winner"],
                    raw=old_line["raw"]["winner"],
                )
        print(lib, len(ids), len(occ), flush=True)
        del occ
    return wins


def stats(result, groups):
    rep = result["libraries"]
    rng = np.random.default_rng(1261211)
    passed = {}
    matrices = {}
    for lib in (*s.FAMILIES, "pooled"):
        rows = groups[lib]
        assert len(rows) == 2 * rep[lib]["pages"]
        for metric in rows[0]:
            totals = np.array([int(x[metric]) for x in rows])
            assert totals.sum() == rep[lib]["measured"][metric]["requests"]
            both = totals[::2] * totals[1::2]
            assert both.sum() == rep[lib]["measured"][metric]["pairs"]
        if lib != "pooled":
            n = len(rows) // 2
            matrices[lib] = rng.integers(n, size=(10000, n))
        for name, delta in rep[lib]["changes"].items():
            x, y = name.split("-")

            def differences(v):
                z = groups[v]
                return np.array(
                    [
                        int(a[x] and b[x]) - int(a[y] and b[y])
                        for a, b in zip(z[::2], z[1::2], strict=True)
                    ]
                )

            selected = s.FAMILIES if lib == "pooled" else (lib,)
            draws = sum(differences(v)[matrices[v]].sum(1) for v in selected)
            z = differences(lib)
            ci = np.percentile(draws / len(z), [2.5, 97.5])
            assert np.array_equal(ci, [delta["lower"], delta["upper"]])
            assert (
                z.mean() == delta["delta"]
                and sum(z > 0) == delta["gains"]
                and sum(z < 0) == delta["losses"]
            )
            passed[lib, name] = (ci[0] > 0, z.sum() * 20 >= -len(z))

    def affirmative(name):
        return passed["pooled", name][0]

    retrieval = affirmative("hybrid-adjusted")
    written = affirmative("joint-previous")
    retain = all(passed[lib, "joint-previous"][1] for lib in s.FAMILIES)
    order = affirmative("hybrid-single") and affirmative("hybrid-reverse")
    half = all(
        rep[k]["measured"]["given"]["pairs"] <= 2 * rep[k]["measured"]["joint"]["pairs"]
        for k in s.FAMILIES
    )
    assert (
        retrieval,
        written,
        retain,
        order,
        half,
        retrieval and written and retain and half,
    ) == tuple(
        result[k]
        for k in (
            "search_pass",
            "writing_pass",
            "retained",
            "order",
            "half",
            "recommend",
        )
    )
    return len(passed)


def main(pin):
    t = s.begin("recount")
    result = s.read("result", pin)
    closure = s.read("sealed", result["sealed"])
    run = s.read("write", closure["write"])
    rank = s.read("rank", run["rank"])
    ranks, answers = seal.replay(run)
    earlier, original = grade.old_records()
    _, first = baseline.old_records(s.centered.VERIFIED)
    choices = paths(rank, ranks, earlier)
    given = old.prior()
    targets = old.references()
    catalog = list(c.consume(s.GRADES, result["ledger"]))
    groups = {k: [] for k in (*s.FAMILIES, "pooled")}
    popularity = Counter()
    for i, r in enumerate(catalog):
        key = divmod(i, 2)
        entry, rec = answers[key]
        lib = entry["library"]
        j = entry["original"]
        gold = targets[j][1]["answers"]
        assert (r["pair"], r["slot"]) == key and r["winners"] == choices[key]
        z = {k: v == ranks[key]["index"] for k, v in choices[key].items()}
        z.update(
            before=truth.expected(original[key][1], gold, lib),
            written=truth.expected(rec, gold, lib),
            given=truth.expected(given[j], gold, lib),
        )
        z["previous"] = z["before"] and z["adjusted"]
        z["raw_joint"] = z["raw"] and truth.expected(first[key][1], gold, lib)
        z["joint"] = z["written"] and z["hybrid"]
        z["matched"] = z["hybrid"] and (z["before"] if r["same"] else z["written"])
        assert all(r[k] == v for k, v in z.items())
        assert r["same"] == (original[key][1]["input"] == rec["input"])
        for cat in (lib, "pooled"):
            groups[cat].append(z)
            for k, v in choices[key].items():
                popularity[cat, k, lib, v] += 1
    for lib in groups:
        for k in ("raw", "adjusted", "single", "note", "reverse", "hybrid"):
            hist = [
                n
                for (category, col, _, _), n in popularity.items()
                if category == lib and col == k
            ]
            assert max(hist) == result["libraries"][lib]["measured"][k]["maximum"]
    n = stats(result, groups)
    assert n == 32 and len(catalog) == 640
    b = result["bindings"] | s.bind(
        s.path("result"), s.R / "recount.py", s.base.R / "recount.py"
    )
    s.publish(
        "recount",
        t,
        b,
        result=pin,
        cases=len(catalog),
        paths=len(choices),
        intervals=n,
        score_vectors=len(choices) * 4,
        passed=True,
        recommend=result["recommend"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
