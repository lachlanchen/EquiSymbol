"""Independent integer comparison, patch witnesses, replies and clustered uncertainty."""

import sys
from collections import Counter
import numpy as np
from safetensors.numpy import load

from research.page_search import rank as baseline, grade as old, recount as truth
from research.visual_dialogue import common as c
from . import study as s, seal, grade


def kernel(q, b):
    """The fixed float32 tree and the page lattice, without Torch."""
    a = np.frombuffer(b, dtype=np.uint8).reshape(-1, 8)
    x = np.stack([a & 15, a >> 4], axis=2).reshape(-1, 16)
    hits = [q[:, k, x[:, k]] for k in range(16)]
    while len(hits) > 1:
        hits = [u + v for u, v in zip(hits[::2], hits[1::2], strict=True)]
    return np.rint(hits[0] * (1 << 20)).astype(np.int64)


def page(raw, d):
    return raw[d["offset"] : d["offset"] + 8 * d["sizes"][0]]


def check_choice(row, qs, model, record, index, info, prior):
    key = row["pair"], row["slot"]
    q = qs[str(2 * key[0] + key[1])]
    assert len(q) == row["width"]
    centroid = model["style"].astype(float)
    k = int(
        np.linalg.norm(
            (q.astype(float).mean(axis=0) - centroid).reshape(3, -1), axis=1
        ).argmin()
    )
    m = int(model["mass" + str(k)].sum())
    a = int(model["quarter"][k])
    assert m == record["totals"][k] and row["style"] == k and row["quarter"] == a
    bg = record["offsets"][row["library"]]
    raw = np.asarray(prior["packed"]["scores"], np.int64)
    assert raw.min() >= 0 and raw.max() <= (1 << 24) * len(q)
    scores = dict(raw=raw, dense=np.array(prior["dense"]["scores"]))
    for name, which, coeff in (
        ("unit", "pooled", 4),
        ("adjusted", "pooled", a),
        ("reference", "full", a),
    ):
        values = raw * (4 * m) - coeff * np.asarray(bg[which][k], np.int64) * len(q)
        saved = row[name]["scores"] if name == "adjusted" else row[name]
        assert values.tolist() == saved
        scores[name] = values
    winners = {name: int(v.argmax()) for name, v in scores.items()}
    i = winners["adjusted"]
    p = key[0] - row["index"] + i
    best = kernel(q, page(index, info[p]))
    assert best.argmax(1).tolist() == row["adjusted"]["path"]
    assert int(best.max(1).sum()) == raw[i]
    err = scores["adjusted"] - scores["reference"]
    margin = int(scores["adjusted"][i] - np.delete(scores["adjusted"], i).max())
    assert margin == row["proof"]["margin"]
    certified = margin > int(np.ptp(err))
    assert certified == row["proof"]["certified"]
    if certified:
        assert winners["reference"] == i
    return winners


def paths(model, record, initial, cases, raw):
    index = c.check(baseline.INDEX, initial["index"]).read_bytes()
    dims = initial["sizes"]
    qs = load(c.check(s.QUERIES, record["questions"]).read_bytes())
    # Recompute every compressed offset on every archived page.
    counts = 0
    for lib in s.FAMILIES:
        pages = [page(index, d) for d in dims if d["library"] == lib]
        for k in range(3):
            q, w = model["bank" + str(k)], model["mass" + str(k)]
            vals = [int(w @ kernel(q, p).max(1)) for p in pages]
            assert vals == record["offsets"][lib]["pooled"][k]
            counts += len(vals)
    assert counts == 960
    return {
        k: check_choice(row, qs, model, record, index, dims, raw[k])
        for k, row in cases.items()
    }


def stats(result, groups):
    rep = result["libraries"]
    rng = np.random.default_rng(s.SEED + 1)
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
    a = "adjusted-raw"
    b = "joint-previous"
    good = all(passed[unit, a][0] for unit in ("pooled", "zh")) and all(
        passed[unit, a][1] for unit in s.FAMILIES
    )
    write = passed["pooled", b][0] and all(passed[unit, b][1] for unit in s.FAMILIES)
    half = all(
        rep[unit]["measured"]["given"]["pairs"]
        <= 2 * rep[unit]["measured"]["joint"]["pairs"]
        for unit in s.FAMILIES
    )
    assert (
        result["search_pass"],
        result["writing_pass"],
        result["half"],
        result["recommend"],
    ) == (good, write, half, good and write and half)
    return len(passed)


def main(pin):
    t = s.begin("recount")
    result = s.read("result", pin)
    closure = s.read("sealed", result["sealed"])
    run = s.read("write", closure["write"])
    rank = s.read("rank", run["rank"])
    fit = s.read("fit", rank["fit"])
    ranks, answers = seal.replay(run)
    earlier, original = grade.old_records(result["verified"])
    initial = s.base.read("rank", s.PANEL)
    model = load(c.check(s.WEIGHTS, fit["weights"]).read_bytes())
    choices = paths(model, rank, initial, ranks, earlier)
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
        z["previous"] = z["before"] and z["raw"]
        z["joint"] = z["written"] and z["adjusted"]
        assert all(r[k] == v for k, v in z.items())
        assert r["same"] == (original[key][1]["input"] == rec["input"])
        for cat in (lib, "pooled"):
            groups[cat].append(z)
            for k, v in choices[key].items():
                popularity[cat, k, lib, v] += 1
    for lib in groups:
        for k in ("dense", "raw", "unit", "reference", "adjusted"):
            hist = [
                n
                for (category, col, _, _), n in popularity.items()
                if category == lib and col == k
            ]
            assert max(hist) == result["libraries"][lib]["measured"][k]["maximum"]
    n = stats(result, groups)
    assert n == 16 and len(catalog) == 640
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
        offsets=960,
        passed=True,
        recommend=result["recommend"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
