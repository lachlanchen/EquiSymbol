"""Check the physical projection independently of the GPU reruns."""

from collections import Counter
import os
import sys
import numpy as np

from research.page_memory import grade as baseline
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write
from . import emit as e, probes

OUT = e.PUBLIC / "result.json"
ROWS = e.PRIVATE / "scores.gz"
DRAWS = 10000
SEED = 20261227


def change(first, current, j):
    ok = current["status"] == "ok"
    at = ok and current["start"] <= j < current["end"]
    same = ok and (first["start"], first["end"]) == (current["start"], current["end"])
    is_hole = at and (j - current["start"] in current["unknown"])
    if ok:
        assert current["changed"] == ([j - current["start"]] if at else [])
        if same:
            assert (
                current["original"] == first["original"]
                and current["locations"] == first["locations"]
            )
        if not at and same:
            assert current["visual"] == first["visual"]
    return dict(
        completed=ok,
        identical=same,
        included=at,
        hole=is_hole,
        unchanged=ok and first["visual"] == current["visual"],
    )


def obstruction(checks, runs, same):
    if "foreign" not in runs:
        return None
    x, y = [runs[k]["answer"] for k in ("own", "foreign")]
    actual = (
        x["status"] == y["status"] == "ok"
        and x["codes"] == y["codes"]
        and x["visual"] != y["visual"]
    )
    pair = checks["own"]["identical"] and checks["foreign"]["identical"]
    if pair:
        assert (
            checks["own"]["hole"]
            and checks["foreign"]["hole"]
            and x["codes"] == y["codes"]
        )
        assert actual is not same
    return dict(preserved=pair, common=pair and not same, anywhere=actual)


def losses(rows):
    if not rows:
        return {"pairs": 0}
    ids = np.random.default_rng(SEED).integers(0, len(rows), (DRAWS, len(rows)))
    counts = {
        k: estimates(np.array([int(row["pressure"][k]) for row in rows]), ids)
        for k in ("preserved", "common", "anywhere")
    }
    return dict(
        pairs=len(rows), **counts, bound=counts["anywhere"]["total"] / (2 * len(rows))
    )


def verify(pin):
    if not __debug__ or sha(e.OUT) != pin:
        raise ValueError("Check the output receipt")
    r = read(e.OUT)
    b = r["bindings"]
    assert (
        b == e.bind(b["source"])
        and r["complete"]
        and sha(e.IMAGES) == r["files"]["pictures"]
    )
    rows = list(load_rows(e.ROWS, r["files"]["rows"]))
    items, anchors, _ = e.control.data(b)
    source, raw, views = items[:3]
    assert r["requests"] == len(rows) == 256
    assert sum(len(x["runs"]) for x in rows) == r["changes"]
    answers = []
    with e.d.witness.Store(e.IMAGES) as archive:
        for x, a in zip(e.panel(source), rows, strict=True):
            i = x["index"]
            assert e.header(x) == a["source"]
            z = a["first"]
            e.compare(z, anchors[i]["outputs"]["page"]["auto"])
            sheet = None
            if z["camera"] != "scan":
                e.d.records.verify(archive, z)
            else:
                sheet = e.d.doc.reconstruct(raw[x["page"]], views[x["page"]])
                if z["status"] == "ok":
                    probes.sealed(z, None, sheet, archive, e.d.witness)
            why, edits = probes.choices(sheet, z)
            assert a["stratum"] == why and a["runs"].keys() == edits.keys()
            flags = {}
            for k, ch in edits.items():
                u = a["runs"][k]
                v = u["answer"]
                assert e.evidence(archive, ch) == dict(ink=u["ink"], site=u["site"])
                probes.sealed(v, ch, sheet, archive, e.d.witness)
                stats = change(z, v, ch.site)
                if k in ("own", "foreign", "outside_own"):
                    assert stats["hole"] == stats["included"]
                else:
                    assert not stats["hole"]
                flags[k] = stats
            same = (
                None
                if "foreign" not in edits
                else a["runs"]["own"]["ink"] == a["runs"]["foreign"]["ink"]
            )
            answers.append(
                dict(
                    index=i,
                    document=x["document"],
                    id=x["id"],
                    stratum=why,
                    identical_crops=same,
                    checks=flags,
                    pressure=obstruction(flags, a["runs"], same),
                )
            )
    return answers, b["source"]


def join(a, old):
    assert all(old[k] == a[k] for k in ("id", "document", "index"))
    return dict(a, prior=old["scores"]["page"]["exact"])


def estimates(v, index):
    low, high = np.percentile(v[index].mean(1), [2.5, 97.5])
    return dict(
        total=int(v.sum()), estimate=float(v.mean()), interval=[float(low), float(high)]
    )


def compare(rows, names, contrasts):
    n = len(rows)
    if n == 0:
        return dict(n=0)
    assert len({x["document"] for x in rows}) == n
    ids = np.random.default_rng(SEED).integers(0, n, (DRAWS, n))
    stats = {}
    same = {}
    for name in names:
        v = [x["checks"][name] for x in rows]
        z = {k: np.array([int(f[k]) for f in v]) for k in v[0]}
        assert (z["hole"] <= z["included"]).all()
        same[name] = z["identical"]
        stats[name] = {k: estimates(vv, ids) for k, vv in z.items()}
    tests = {}
    for u, v in contrasts:
        d = same[u] - same[v]
        tests[u + "_minus_" + v] = dict(
            **estimates(d, ids), gains=int((d > 0).sum()), losses=int((d < 0).sum())
        )
    return dict(n=n, measurements=stats, contrasts=tests)


def summary(rows):
    inside = [x for x in rows if x["stratum"] == "eligible"]
    both = [x for x in inside if "foreign" in x["checks"]]
    core = ["own", "same", "next"]
    paired = [("own", "same"), ("next", "same")]
    overall = compare(inside, core, paired)
    exterior = compare(
        both,
        core + ["outside_same", "outside_own", "foreign"],
        paired
        + [("own", "foreign"), ("outside_own", "outside_same"), ("own", "outside_own")],
    )
    split = {
        name: compare([x for x in inside if x["prior"] == level], core, paired)
        for name, level in (("prior_exact", 1), ("prior_miss", 0))
    }
    stable = overall["measurements"]["own"]["identical"] if inside else None
    return dict(
        queries=len(rows),
        enrollment=dict(Counter(x["stratum"] for x in rows)),
        obstruction=losses(both),
        same_crops=sum(bool(x["identical_crops"]) for x in both),
        inside=overall,
        matched=exterior,
        earlier=split,
        reached=(stable["total"] if stable else 0) / len(rows),
        passes=bool(
            len(inside) >= 128
            and stable["estimate"] >= 0.9
            and stable["interval"][0] > 0.8
        ),
    )


def main(pin, control):
    os.umask(0o077)
    cg, t = e.d.c.setup((OUT, ROWS), cpu=True)
    rows, source = verify(pin)
    assert control == sha(baseline.OUT)
    old = read(baseline.OUT)
    assert old["complete"] and old["bindings"]["freeze"] == source
    scores = list(load_rows(baseline.PAGES, old["files"]["documents"]))
    joined = [join(x, scores[x["index"]]) for x in rows]
    h = save_rows(ROWS, joined)
    assert list(load_rows(ROWS, h)) == joined
    result = summary(joined)
    cost = e.d.c.cpu_cost(cg, t)
    assert cost["seconds"] <= 1800
    write(
        OUT,
        dict(
            **result,
            verified=True,
            files=dict(scores=h),
            responses=pin,
            baseline=control,
            code=sha(__file__),
            seed=SEED,
            draws=DRAWS,
            cost=cost,
        ),
    )
    print("verified", result["passes"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
