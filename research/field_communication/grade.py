"""Whole-document resampling of fixed-weight interventions."""

from __future__ import annotations
import os
import sys
import numpy as np
from research.page_memory import grade as baseline, scans
from research.stream_legend import sha, read, write
from research.stream_exam_kit import save_rows, load_rows
from . import emit as e
from .memory import SWITCHES

SEED = 301276
DRAWS = 10000
OUT = e.PUBLIC / "result.json"
ROWS = e.PRIVATE / "scores.gz"


def verify(pin, comparison):
    if (
        not __debug__
        or not pin
        or not comparison
        or sha(e.OUT) != pin
        or sha(baseline.OUT) != comparison
    ):
        raise ValueError("Require two external receipts")
    record = read(e.OUT)
    b = record["bindings"]
    before = read(baseline.OUT)
    assert record["complete"] and b == e.bind(b["source"])
    assert before["complete"] and before["bindings"]["freeze"] == b["source"]
    assert record["files"]["images"] == sha(e.IMAGES)
    items, anchor, prior = e.data(b)
    rows = list(load_rows(e.ROWS, record["files"]["rows"]))
    assert record["checks"] == e.conditions(rows)
    old = list(load_rows(baseline.PAGES, before["files"]["documents"]))
    assert len(old) == len(rows)
    source, raw, views = items[:3]
    with e.d.witness.Store(e.IMAGES) as archive:
        for pid, xs in e.d.doc.index(source).items():
            sheet = e.d.doc.reconstruct(raw[pid], views[pid])
            for x in xs:
                i = x["index"]
                e.validate(x, rows[i], anchor[i])
                assert all(
                    old[i][k] == x[k] for k in ("document", "clean", "index", "id")
                )
                for y in rows[i]["answers"].values():
                    if y["camera"] == "lines":
                        e.d.records.verify(archive, y)
                    else:
                        assert y["camera"] == "scan"
                        archive.replay(
                            {
                                k: v
                                for k, v in y.items()
                                if k not in ("camera", "logit")
                            },
                            sheet,
                            x["length"],
                        )
    return rows, old, prior, record["checks"]


def score(a, former, reference):
    r = a["answers"]
    b = a["source"]
    grades = {k: scans.s.row_score(r[k], reference) for k in SWITCHES}
    assert grades["11"] == former["scores"]["page"]

    def delta(keys):
        return any(r["11"].get(k) != r["00"].get(k) for k in keys)

    return dict(
        **{k: b[k] for k in ("index", "id", "document", "clean")},
        windows=a["checks"]["11"]["windows"],
        scores=grades,
        moved=delta(("start", "end", "locations")),
        ink=delta(("original",)),
        projected=delta(("visual",)),
        spelling=delta(("text",)),
    )


def effects(v):
    both, a, b, none = np.moveaxis(np.asarray(v, dtype=float), -1, 0)
    early = ((a - none) + (both - b)) * 0.5
    late = ((b - none) + (both - a)) * 0.5
    assert np.allclose(early + late, both - none, atol=1e-12, rtol=0)
    return {
        "total": both - none,
        "early": early,
        "late": late,
        "interaction": both - a - b + none,
    }


def describe(rows, draws=DRAWS):
    if not rows:
        return dict(n=0)
    names, index = np.unique([r["document"] for r in rows], return_inverse=True)
    k = len(names)
    n = np.bincount(index)
    y = np.asarray(
        [
            [[r["scores"][a][f] for a in SWITCHES] for f in ("anls", "exact")]
            for r in rows
        ]
    )
    total = np.zeros((k, 2, 4))
    np.add.at(total, index, y)
    rng = np.random.Generator(np.random.PCG64(SEED))
    blocks = []
    for start in range(0, draws, 128):
        indices = rng.integers(k, size=(min(draws - start, 128), k))
        blocks.append(total[indices].sum(1) / n[indices].sum(1)[:, None, None])
    sample = effects(np.concatenate(blocks))
    actual = effects(y.mean(0))

    def report(j):
        v = y[:, j]
        est = {}
        for name, a in actual.items():
            ci = np.quantile(sample[name][:, j], [0.025, 0.975]).tolist()
            est[name] = dict(change=float(a[j]), interval=ci)
        return dict(
            means=dict(zip(SWITCHES, v.mean(0).tolist(), strict=True)),
            gains=int((v[:, 0] > v[:, 3]).sum()),
            losses=int((v[:, 0] < v[:, 3]).sum()),
            effects=est,
        )

    return dict(
        n=len(rows),
        documents=k,
        anls=report(0),
        exact=report(1),
        changed={
            x: sum(int(r[x]) for r in rows)
            for x in ("moved", "ink", "projected", "spelling")
        },
    )


def analysis(rows, draws=DRAWS):
    def multi(r):
        return r["windows"] > 1

    parts = {
        "all": rows,
        "multiple": [x for x in rows if multi(x)],
        "clean": [x for x in rows if x["clean"]],
        "clean_multiple": [x for x in rows if x["clean"] and multi(x)],
        "other": [x for x in rows if not multi(x)],
    }
    results = {k: describe(v, draws) for k, v in parts.items()}
    assert not any(results["other"].get("changed", {}).values())
    active = results["multiple"]
    outcome = "unavailable"
    if active["n"]:
        lo, hi = active["anls"]["effects"]["total"]["interval"]
        outcome = "gain" if lo > 0 else "loss" if hi < 0 else "unresolved"
    return dict(samples=results, primary=outcome)


def main(pin, comparison):
    os.umask(0o077)
    cg, t = e.d.c.setup((OUT, ROWS), cpu=True)
    rows, control, prior, info = verify(pin, comparison)
    gold = scans.s.earlier.official(prior)
    grades = [score(x, c, y) for x, c, y in zip(rows, control, gold, strict=True)]
    assert len(grades) == 5349 and sum(x["clean"] for x in grades) == 1897
    h = save_rows(ROWS, grades)
    fresh = list(load_rows(ROWS, h))
    assert fresh == grades
    result = analysis(fresh)
    cost = e.d.c.cpu_cost(cg, t)
    assert cost["seconds"] <= 1800
    write(
        OUT,
        dict(
            **result,
            checks=info,
            rows=h,
            bindings=dict(
                responses=pin,
                reference=comparison,
                code=sha(__file__),
                score=sha(scans.s.__file__),
                original=sha(scans.s.earlier.__file__),
            ),
            bootstrap=dict(seed=SEED, draws=DRAWS),
            complete=True,
            cost=cost,
        ),
    )
    print("verified", result["primary"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
