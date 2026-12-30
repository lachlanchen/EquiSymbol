"""Independent whole-story resampling and leave-one-annotator-out recount."""

from collections import Counter, defaultdict
import re
from math import isclose
import string
import sys

import numpy as np

from . import study as s, census, seal, emit
from .study import c


def tokens(x):
    v = "".join(ch for ch in x.lower() if ch not in string.punctuation)
    return tuple(t for t in re.sub(r"\b(?:a|an|the)\b", " ", v).split())


def scores(words, x):
    y = tokens(x)
    bag = Counter(y)
    hits = []
    exact = []
    for a in words:
        z = tokens(a)
        exact.append(float(z == y))
        size = len(z) + len(y)
        hits.append(2 * sum((Counter(z) & bag).values()) / size if size else 1.0)

    def combine(v):
        # Holding out an annotation can only cost one move down the order.
        u = sorted(v, reverse=True)
        return ((len(u) - 1) * u[0] + u[min(1, len(u) - 1)]) / len(u)

    return combine(exact), combine(hits)


def close(a, b):
    assert isclose(a, b, rel_tol=3e-12, abs_tol=1e-12), (a, b)
    return abs(a - b)


def aliases():
    for a in ("current", "words", "motion", "joint"):
        for view in emit.methods(a):
            yield a, view, a + ("_" + view if view != "clean" else "")


def recount(pin):
    result = s.read("result", pin)
    release = s.read("seal", result["seal"])
    assert (
        release["verified"] and result["seed"] == 30270102 and result["draws"] == 10000
    )
    runs = seal.open_runs(release["runs"])
    for run in runs.values():
        for k in run["files"]:
            s.file(run, k)
    raw = c.read(census.DEV, census.d.DEV)["data"]
    assert len(raw) == 500
    labels = {}
    stories = defaultdict(list)
    for i, r in enumerate(raw):
        stories[r["source"]].append(i)
        for j, q in enumerate(r["questions"]):
            v = [r["answers"], *r["additional_answers"].values()]
            assert all(a[j]["turn_id"] == j + 1 == q["turn_id"] for a in v)
            labels[i, j] = [a[j]["input_text"] for a in v]
    assert len(labels) == 7983
    names = tuple(aliases())
    assert len(names) == 17
    by = {}
    quality = {}
    table = list(s.rows(result, "scores.jsonl.gz"))
    assert len(table) == 105379 == result["records"]
    af = {(r["arm"], r["mode"], r["index"], r["turn"]): r for r in table}
    assert len(af) == len(table)
    diff = 0.0
    for a, mode, key in names:
        rows = list(seal.rows(runs[a], mode))
        strict = {}
        replies = {}
        official = []
        for r in rows:
            i, j = r["index"], r["turn"]
            v = af.pop((a, mode, i, j))
            assert r["domain"] == v["domain"] == raw[i]["source"]
            assert (
                r["prior"] == v["prior"]
                and v["display"] == r.get("display")
                and v["original"] == r.get("original")
            )
            p = r.get("text") or ""
            used = not r["failure"] and bool(p.strip())
            assert used == v["valid"] and (i, j) not in strict
            em, f1 = scores(labels[i, j], p)
            diff = max(diff, close(em, v["official_em"]), close(f1, v["official_f1"]))
            official.append((em, f1))
            if not used:
                em = f1 = 0.0
            diff = max(diff, close(em, v["em"]), close(f1, v["f1"]))
            strict[i, j] = (em, f1, used)
            replies[i, j] = v["display"]
        full = result["reports"][key]
        for title, take in (
            ("first", lambda ij: ij[1] == 0),
            ("later", lambda ij: ij[1] > 0),
            ("all", lambda _: True),
        ):
            arr = np.array([u for k, u in strict.items() if take(k)])
            m = full[title]
            assert len(arr) == m["n"] and arr[:, 2].sum() == m["usable"]
            close(arr[:, 0].mean(), m["em"])
            close(arr[:, 1].mean(), m["f1"])
        quality[key] = (arr[:, 1].mean(), arr[:, 2].sum(), len(arr))
        if mode != "archive":
            assert set(strict) == set(labels)
            check = result["official"][key]["overall"]
            for j, field in enumerate(("em", "f1")):
                assert (
                    abs(np.mean([t[j] for t in official]) * 100 - check[field])
                    <= 0.05000001
                )
            by[key] = strict, replies
        else:
            assert len(strict) == 400
    assert not af
    return result, stories, by, quality, diff


def resample(stories):
    rng = np.random.default_rng(30270102)
    return np.hstack(
        [
            rng.choice(stories[z], size=(10000, 100))
            for z in ("mctest", "gutenberg", "race", "cnn", "wikipedia")
        ]
    )


def verify_pairs(report, draws, answers):
    widest = 0.0
    total = 0
    positive = {}
    for key, pair in report["pairs"].items():
        a, b = key.split("-")
        (va, pa), (vb, pb) = answers[a], answers[b]
        grid = np.zeros((2, 500, 8))
        for u, (em, f1, ok) in va.items():
            i, j = u
            de = em - vb[u][0]
            df = f1 - vb[u][1]
            grid[int(j > 0), i] += [
                1,
                pa[u] != pb[u],
                de,
                df,
                de > 1e-12,
                df > 1e-12,
                de < -1e-12,
                df < -1e-12,
            ]
        for h, x in zip(
            ("first", "later", "all"), (grid[0], grid[1], grid.sum(0)), strict=True
        ):
            y = pair[h]
            n, m, e, f, ep, fp, en, fn = x.sum(0)
            assert y["n"] == n and y["different"] == m
            # Directly index the sampled stories, independently of the count matrix.
            ratio = np.vstack([x[:, :4][idx].sum(1) for idx in np.split(draws, 25)])
            for j, (kind, z, p, w) in enumerate((("em", e, ep, en), ("f1", f, fp, fn))):
                a1 = y[kind]
                assert a1["better"] == p and a1["worse"] == w
                close(a1["mean"], z / n)
                low, high = np.quantile(ratio[:, 2 + j] / ratio[:, 0], [0.025, 0.975])
                widest = max(widest, close(low, a1["ci"][0]), close(high, a1["ci"][1]))
                if h == "later" and kind == "f1":
                    positive[key] = bool(low > 0)
                total += 1
    assert total == 90
    return widest, total, positive


def main(pin):
    t, b = s.begin(
        "check", s.path("result"), s.R / "check.py", s.R / "grade.py", s.R / "seal.py"
    )
    assert __debug__
    report, stories, by, quality, score = recount(pin)
    widest, n, p = verify_pairs(report, resample(stories), by)
    motion = p["motion-words"] and p["motion-motion_neutral"]
    words = p["words-current"]
    r = report["decision"]
    assert motion == r["memory"] and words == r["words"]
    eligible = {}
    for a in ("motion", "words"):
        accuracy, replies, total = quality[a]
        use = (
            accuracy > 0.40
            and replies / total >= 0.95
            and p[a + "-joint"]
            and p[a + "-" + a + "_substitute"]
        )
        assert use == r["application"][a]["qualified"]
        eligible[a] = use
    option = (
        "motion"
        if motion and eligible["motion"]
        else ("words" if not motion and words and eligible["words"] else None)
    )
    assert r["choice"] == option
    s.finish(
        "check",
        t,
        b,
        result=pin,
        verified=True,
        choice=option,
        intervals=n,
        max_interval_difference=widest,
        max_score_difference=score,
        records=report["records"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
