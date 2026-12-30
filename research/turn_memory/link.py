"""Compare the native and companion readers on exactly the same two pictures.

This is a secondary crossover on reused data. Match before aggregating. Keep
unreadable, unavailable and interrupted attempts. No training or decoding.
"""

import sys
from zipfile import ZipFile

import numpy as np
from research.reading_conversation import study as t, score as larger, emit as camera
from . import study as s, grade as g, emit as e, seal
from .study import c


def sample(domains, groups, seed, reps):
    rng = np.random.Generator(np.random.PCG64(seed))
    pieces = []
    for group in groups:
        ids = [j for j, d in enumerate(domains) if d == group]
        if not ids:
            raise ValueError("Empty domain")
        pieces.append(rng.choice(ids, size=(reps, len(ids))))
    drawn = np.concatenate(pieces, axis=1)
    if sorted(groups) != sorted(set(domains)) or drawn.shape != (reps, len(domains)):
        raise ValueError("Incomplete domain roster")
    return drawn


def compare(mine, other, draw):
    """Each story has four turns. Pair all scores within story before drawing."""
    aa, bb = (np.asarray(m, "f8") for m in (mine, other))
    if (
        aa.shape != bb.shape
        or aa.shape != (draw.shape[1], 4, 3)
        or not all(((0 <= v) & (v <= 1)).all() for v in (aa, bb))
    ):
        raise ValueError("Expected complete sets of four scores")

    def one(da, db):
        gaps = (da - db).mean(axis=1)
        scores = gaps[draw].mean(axis=1)
        lo, hi = np.percentile(scores, [2.5, 97.5], axis=0)
        return {
            name: dict(
                n=int(da.shape[0] * da.shape[1]),
                a=float(da[:, :, j].mean()),
                b=float(db[:, :, j].mean()),
                delta=float(gaps[:, j].mean()),
                more=int((da[:, :, j] > db[:, :, j]).sum()),
                less=int((da[:, :, j] < db[:, :, j]).sum()),
                interval=[float(lo[j]), float(hi[j])],
            )
            for j, name in enumerate(("f1", "em", "usable"))
        }

    return {
        k: one(aa[:, span], bb[:, span])
        for k, span in dict(
            first=slice(1), later=slice(1, None), all=slice(None)
        ).items()
    }


def inputs(stories):
    roster, path, alternate = t.panel()
    assert roster == stories and t.PANEL == s.PARTIAL and g.d.PIN == t.OFFICIAL
    ids = {}
    addrs = {}
    with ZipFile(path) as bank:
        for i, (source, donor, paper, queries) in enumerate(e.cases("archive")):
            story = roster[i]
            assert story["id"] == e.census.d.address(source["id"])
            assert source["prior"] and story["domain"] == source["domain"]
            assert source["index"] == donor and donor not in ids
            ids[donor] = i
            images, asks = camera.task(bank, story, roster[alternate[i]])
            assert images["intact"][0] == paper and len(queries) == 4
            for j, (q, view) in enumerate(zip(queries, asks, strict=True)):
                assert view[0] == q
                addrs[i, j] = (c.digest(paper), c.digest(q))
    assert len(ids) == 100 and len(addrs) == 400
    return ids, addrs


def main(native, companion):
    assert __debug__
    now, deps = s.begin(
        "link",
        s.R / "link.py",
        s.R / "grade.py",
        s.R / "emit.py",
        s.R / "seal.py",
        s.path("check"),
        t.path("check"),
        t.R / "study.py",
        t.R / "score.py",
        t.R / "emit.py",
        t.R / "seal.py",
    )
    one = s.read("check", native)
    two = t.read("check", companion)
    assert one["verified"] and two["stories"] == 100 and two["votes"] == 1200
    x = s.read("result", one["result"])
    y = t.read("result", two["result"])
    runs = g.ready(x["seal"])
    stories, long = larger.opened(y["seal"])
    ids, pairs = inputs(stories)
    groups = [r["domain"] for r in stories]
    picked = sample(groups, g.GROUPS, s.SEED, g.REP)
    assert all(groups.count(a) == 20 for a in g.GROUPS)
    assert set(runs) == set(e.POLICIES)

    def blank():
        return np.full((100, 4, 3), np.nan)

    matrices = {a: blank() for a in (*e.POLICIES, "intact", "single")}
    for a in e.POLICIES:
        seen = set()
        for r in seal.rows(runs[a], "archive"):
            key = (ids[r["index"]], r["turn"])
            assert key not in seen and pairs[key] == (r["media"], r["query"])
            assert r["index"] == r["source"] and r["domain"] == groups[key[0]]
            seen.add(key)
        assert seen == set(pairs)
    for r in s.rows(x, g.TABLE):
        if r["mode"] != "archive":
            continue
        i = ids[r["index"]]
        assert r["domain"] == groups[i] and r["prior"]
        item = matrices[r["arm"]][i, r["turn"]]
        assert np.isnan(item).all()
        item[:] = (r["f1"], r["em"], r["valid"])
    for r, reported in zip(t.rows(y, larger.ROWS), long, strict=True):
        assert all(r[k] == reported[k] for k in ("i", "turn", "mode"))
        i, j = r["i"], r["turn"]
        assert groups[i] == r["domain"]
        if r["mode"] == "exchanged":
            continue
        item = matrices[r["mode"]][i, j]
        assert np.isnan(item).all()
        item[:] = (r["f1"], r["em"], r["usable"])
    for a, m in matrices.items():
        ref = (
            x["reports"][g.title(a, "archive")]["all"]
            if a in runs
            else y["overall"][a]["all"]
        )
        assert ref["n"] == 400 and ref["usable"] == m[:, :, 2].sum()
        assert (
            max(abs(ref[k] - m[:, :, j].mean()) for j, k in enumerate(("f1", "em")))
            < 1e-12
        )
    comparisons = {
        a + "-" + b: compare(matrices[a], matrices[b], picked)
        for a in e.POLICIES
        for b in ("intact", "single")
    }
    names = ("f1", "em", "usable")
    domains = {
        q: {
            a: dict(
                zip(names, m[[z == q for z in groups], 1:].mean(axis=(0, 1)).tolist())
            )
            for a, m in matrices.items()
        }
        for q in g.GROUPS
    }
    s.finish(
        "link",
        now,
        deps,
        native=native,
        companion=companion,
        stories=len(ids),
        questions=len(pairs),
        original_cases=4 * len(pairs),
        companion_cases=2 * len(pairs),
        reused_first_questions=100,
        intervals=len(comparisons) * 9,
        domains_later=domains,
        contrasts=comparisons,
        seed=s.SEED,
        draws=g.REP,
        choice=one["choice"],
        secondary=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
