"""Recount from the original book addresses, actual stops and the released matrix.

Use integer sets for both-question counts, and resample the individual rows
directly rather than reusing the summarizer's matrix of multiplicities.
"""

from collections import defaultdict, Counter
import sys
import re
import numpy as np
from . import study as s
from .study import c, prior

F = ("fixed_cells", "proportional")
C = (*F, "grid_pair", "proportional_pair", "both_prints", "passage")


def strip(t):
    return re.sub(r"\s+", "", t or "")


def references(study):
    book = c.read(prior.TRIAL, prior.SOURCE)["data"]
    by_id = defaultdict(list)
    for work in book:
        for page in work["paragraphs"]:
            digest = c.digest("volume-1261227\n" + page["context"])
            by_id[digest].append((work["title"].rsplit("_", 1)[0], page))
    gold = {}
    titles = []
    keys = list(c.consume(s.KEYS, study["files"][s.KEYS.name]))
    assert len(keys) == study["passages"]
    earlier = prior.read("reserve", study["prior"])
    excluded = {
        p["id"] for p in c.consume(prior.QUESTIONS, earlier["files"]["questions"])
    }
    assert len(excluded) == 192 and not excluded & {r["id"] for r in keys}
    for i, ref in enumerate(keys):
        assert ref["article"] == i + 192
        candidates = [
            (title, p)
            for title, p in by_id[ref["id"]]
            if title == ref["edition"]
            and all(
                t["k"] < len(p["qas"]) and p["qas"][t["k"]]["id"] == t["publisher"]
                for t in ref["addresses"]
            )
        ]
        assert len(candidates) == 1
        title, page = candidates[0]
        titles.append(title)
        assert len(ref["addresses"]) == 2
        for j, u in enumerate(ref["addresses"]):
            q = page["qas"][u["k"]]
            accepted = []
            for alt, z in enumerate(q["answers"]):
                raw = z["text"]
                start = z["answer_start"]
                if (
                    0 < len(strip(raw)) <= 128
                    and start >= 0
                    and page["context"].startswith(raw, start)
                ):
                    accepted.append(
                        dict(
                            text=raw,
                            start=start,
                            stop=start + len(raw),
                            alternative=alt,
                        )
                    )
            assert accepted and accepted == u["gold"]
            gold[i, j] = {strip(z["text"]) for z in accepted}
    return keys, titles, gold


def analysis(meta, closed, result):
    keys, titles, gold = references(meta)
    n = len(keys)
    seen = set()
    tally = defaultdict(Counter)
    ok = defaultdict(set)
    literal = {}
    dur = Counter()
    for r in c.consume(s.LEDGER, closed["ledger"]):
        i = r["article"] - 192
        h = r["arm"], r["mode"]
        q, f = r["question"], r["layout"]
        key = h, i, q, f
        assert r["id"] == keys[i]["id"] and r["edition"] == titles[i]
        assert i == r["index"] and key not in seen
        seen.add(key)
        actual = literal[key] = strip(r["answer"])
        asp = tally[h, f]
        truth = gold[i, q]
        hit = actual in truth
        stopped = r["stop"] in ("stop", "close")
        asp["clear"] += r["clear"]
        asp["stopped"] += stopped
        asp["cap"] += not stopped
        asp["steps"] += r["steps"]
        asp["large"] += r["size"] > 128
        asp["extra"] += int(
            r["clear"] and not hit and any(actual.find(v) >= 0 for v in truth)
        )
        asp["fragment"] += int(
            r["clear"] and not hit and any(v.find(actual) >= 0 for v in truth)
        )
        dur[h[0]] += r["seconds"]
        success = stopped and r["clear"] and r["size"] < 129 and hit
        asp["exact"] += int(success)
        if success:
            ok[h, i, f].add(q)
    assert len(seen) == closed["records"] == 12 * n + 1536
    values = {}
    hits = {}
    for k in ("plane", "mean", "tilt"):
        for mode in ("normal", "no_question", "no_passage"):
            h = k, mode
            expected = result["results"][k][mode]
            m = n if mode == "normal" else 64
            assert m == expected["n"]
            mat = []
            endpoints = [set() for _ in C]
            for i in range(m):
                for face in F:
                    a, b = [literal[h, i, q, face] for q in (0, 1)]
                    tally[h, face]["repeated"] += int(a == b and bool(a))
                a, b = [ok[h, i, face] for face in F]
                trial = (
                    a,
                    b,
                    {0} if len(a) == 2 else set(),
                    {0} if len(b) == 2 else set(),
                    a & b,
                    {0} if len(a & b) == 2 else set(),
                )
                for t, x in enumerate(trial):
                    endpoints[t].update((i, q) for q in x)
                mat.append([len(j) for j in trial])
            for f in F:
                assert dict(tally[h, f]) == expected["records"][f]
            assert expected["counts"] == dict(zip(C, map(len, endpoints)))
            matrix = np.array(mat)
            assert set(titles[:m]) == set(expected["by_book"])
            for title, b in expected["by_book"].items():
                sub = matrix[[t == title for t in titles[:m]]]
                assert b["passages"] == len(sub)
                for j, w in enumerate(C):
                    assert sub[:, j].sum() == b[w]
            if mode == "normal":
                values[k] = matrix
                hits[k] = endpoints
    intervals = 0
    noise = 0.0
    sample = np.random.Generator(np.random.PCG64(1261229)).choice(n, size=(10000, n))
    assert len(result["comparisons"]) == 3
    lower = {}
    for code, line in result["comparisons"].items():
        a, b = code.split("-")
        diff = values[a] - values[b]
        for j, name in enumerate(C):
            d = line[name]
            left = hits[a][j]
            right = hits[b][j]
            assert d["positive"] == len(left - right)
            assert d["negative"] == len(right - left)
            denom = (2 if j in (0, 1, 4) else 1) * n
            assert d["n"] == denom
            pt = diff[:, j].sum() / denom
            assert abs(pt - d["difference"]) < 1e-12
            ci = np.quantile(diff[:, j][sample].sum(axis=1) / denom, [0.025, 0.975])
            noise = max(noise, float(abs(ci - d["ci"]).max()))
            lower[code, name] = ci[0]
            intervals += 1
    assert noise < 1e-12 and intervals == 18
    primary = lower["tilt-mean", "passage"] > 0 and lower["tilt-plane", "passage"] > 0
    assert primary == result["decision"]["passed"]
    admissible = []
    for k in ("mean", "tilt"):
        con = k + "-plane"
        worst = max(
            tally[(k, e), f]["exact"] for f in F for e in ("no_passage", "no_question")
        )
        possible = (
            worst <= 16
            and len(hits[k][3]) * 4 >= n
            and lower[con, "passage"] > 0
            and min(lower[con, "grid_pair"], lower[con, "proportional_pair"]) > -0.03
        )
        if possible:
            admissible.append(k)
        assert possible == result["decision"]["eligibility"][k]["passed"]
    local = (
        "plane"
        if not admissible
        else "tilt"
        if primary and "tilt" in admissible
        else admissible[0]
    )
    assert local == result["decision"]["local"]
    return dict(
        admitted=admissible,
        primary=bool(primary),
        local=local,
        comparisons=intervals,
        questions=len(gold),
        passages=n,
        seconds=dur,
        maximum_drift=noise,
        rows=len(seen),
    )


def training(fit, meta):
    path = s.W / "weights"
    rows = list(c.consume(path / "training-curve.jsonl.gz", fit["curve"]))
    lessons = list(c.consume(s.LESSONS, meta["files"][s.LESSONS.name]))
    order = list(
        np.random.Generator(np.random.PCG64(1261228)).permutation(len(lessons))
    )
    assert len(rows) == (len(order) + 7) // 8 == fit["steps"]
    assert fit["first_verified"] and rows[0]["first_exact"]
    questions = actions = positions = 0
    ids = []
    for j, r in enumerate(rows):
        part = [lessons[i] for i in order[8 * j : 8 * j + 8]]
        ids.append([(p["id"], p["i"]) for p in part])
        assert r["questions"] == len(part) and r["update"] == j + 1
        views = [p for item in part for p in item["examples"]]
        assert len(views) == 2 * len(part)
        assert r["labels"] == sum(len(p["target"]) for p in views)
        assert r["tokens"] == sum(
            len(p["turn"]["ids"]) + len(p["target"]) - 1 for p in views
        )
        for key in ("mean", "tilt"):
            d = r["arms"][key]
            assert d["largest"] >= d["tilt"] - 5e-5 and d["tilt"] >= d["ce"] - 5e-5
        actions += r["labels"]
        positions += r["tokens"]
        questions += r["questions"]
    assert c.digest(c.orjson.dumps(ids)) == fit["order"]
    assert (
        questions == meta["training"]
        and actions == meta["actions"]
        and positions == meta["positions"]
    )
    for k in ("mean", "tilt"):
        c.check(path / (k + ".safetensors"), fit["updates"][k]["sha"])
    return dict(
        steps=len(rows), questions=questions, positions=positions, actions=actions
    )


def main(pin):
    start = s.begin("recount")
    grade = s.read("result", pin)
    closed = s.read("sealed", grade["sealed"])
    assert closed["closed"] and not closed["labels_read"]
    meta = s.read("data", closed["data"])
    fit = s.read("fit", closed["fit"])
    checks = analysis(meta, closed, grade)
    train = training(fit, meta)
    binding = grade["bindings"] | s.bind(s.R / "recount.py", s.path("result"))
    s.publish(
        "recount", start, binding, result=pin, passed=True, training=train, **checks
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
