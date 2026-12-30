"""Joint evaluation against the authored rationale and the answer from one annotator."""

from __future__ import annotations
from collections import Counter, defaultdict
from itertools import chain
from dataclasses import asdict
from hashlib import sha256
import sys
import numpy as np
import orjson

from research.scientific_reading import study as sc, papers, grade as old
from . import study as s, inputs, emit, mapping as geom
from .study import c

GRADES = "credit.jsonl.gz"
MAP = "glyph-centers.jsonl.gz"
PRIOR = "a3e3387d327fc45ea9adcc6e7f511f005cdf90911007179dc8e0818d706619c7"
ORIGINAL = sc.W / "camera-scores.jsonl.gz"
SCORES = (
    "hit1",
    "hit5",
    "page1",
    "page5",
    "valid",
    "exact",
    "f1",
    "joint_exact",
    "joint_f1",
)


def checked(digest):
    gate = s.read("seal", digest)
    assert gate["verified"]
    run = s.read("read", gate["source"])
    for f in run["files"]:
        s.file(run, f)
    return run


def earlier():
    return {
        (r["id"], r["prompt"]): {
            k: r["arms"]["match"][k]
            for k in ("hit1", "hit5", "exact", "f1", "joint_f1", "joint_exact")
        }
        for r in c.consume(ORIGINAL, PRIOR)
    }


def frames(run):
    for (meta, path, qs), rec in zip(
        inputs.records(run["downloads"]), s.rows(run, emit.NAME), strict=True
    ):
        assert meta["id"] == rec["id"] and len(qs) == rec["count"]
        planes = [] if rec["error"] else list(geom.index(path, rec["meta"]["sheets"]))
        print("paper", meta["ordinal"], "pages", len(planes), flush=True)
        yield dict(id=rec["id"], planes=list(map(asdict, planes)))


def annotation(ans, table, regions):
    item = old.reference(ans, {})
    audit = []
    for raw in ans["answer"]["evidence"]:
        if not raw:
            continue
        if raw.startswith("FLOAT SELECTED"):
            audit.append(dict(phrase=c.digest(raw), status="figure"))
        else:
            audit.append(geom.locate(raw, table))
    pages = {t["page"] for t in audit if t["status"] == "located"}
    fields = {i for t in audit for i in geom.supported(t, regions)}
    for t in audit:
        if "points" in t:
            t["position_digest"] = sha256(orjson.dumps(t["points"])).hexdigest()
            t["mapped"] = len(t.pop("points"))
    return item | dict(pages=sorted(pages), sites=sorted(fields), audit=audit)


def ranked(doc, i, arm):
    if not doc["requests"]:
        return [], None
    cell = doc["requests"][i]
    if cell["error"]:
        return [], None
    run = cell["arms"][arm]
    return [h["location"] for h in run["order"]], run["packet"]["reply"]


def route(doc, choice, refs, rotated=False):
    order, reply = choice
    pages = list(dict.fromkeys(doc["regions"][j]["page"] for j in order))
    good = set(chain.from_iterable(r["sites"] for r in refs))
    gold = set(chain.from_iterable(r["pages"] for r in refs))
    seen = old.quality(order, good)
    visible = old.quality(pages, gold)
    item = {k: seen[k] for k in ("hit1", "hit5")}
    item.update(page1=visible["hit1"], page5=visible["hit5"])
    if not rotated:
        output = None
        if reply:
            output = dict(
                kind=reply["source"], text=reply["proposed"]["text"], error=None
            )
        answer = old.delivered(output, order[0] if order else None, refs)
        item.update({k: answer[k] for k in SCORES[4:]})
    return item


def ledger(run, maps):
    original = papers.original("dev")[1]
    scores = earlier()
    assert len(scores) == 1005
    for (meta, path, qs), rec, layout in zip(
        inputs.records(run["downloads"]),
        s.rows(run, emit.NAME),
        c.consume(s.W / MAP, maps),
        strict=True,
    ):
        assert meta["id"] == rec["id"] == layout["id"]
        planes = [geom.Plane(**v) for v in layout["planes"]]
        for i, (q, a) in enumerate(
            zip(qs, original[meta["arxiv"]]["qas"], strict=True)
        ):
            assert q["key"] == c.digest(a["question_id"])
            refs = [annotation(r, planes, rec["regions"]) for r in a["answers"]]
            reviewed = {n: route(rec, ranked(rec, i, n), refs) for n in emit.ARMS}
            donor = inputs.partner(i, qs)
            if donor is not None:
                reviewed["exchanged"] = route(
                    rec, ranked(rec, donor, "match"), refs, True
                )
            yield dict(
                id=rec["id"],
                question=q["key"],
                index=i,
                annotation=[
                    {k: r[k] for k in ("kind", "pages", "sites", "audit")} for r in refs
                ],
                available=not rec["error"],
                mapped=any(r["pages"] for r in refs),
                reachable=any(r["sites"] for r in refs),
                donor=donor,
                methods=reviewed,
                segmented=scores[rec["id"], q["key"]],
            )


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["id"]].append(r)
    aggregate = {}
    for k in (*emit.ARMS, "exchanged", "segmented"):

        def get(x):
            return x[k] if k == "segmented" else x["methods"].get(k)

        parts = [[get(x) for x in vs if get(x) is not None] for vs in groups.values()]
        parts = [z for z in parts if z]
        all_rows = list(chain.from_iterable(parts))
        if not all_rows:
            continue
        measures = tuple(sorted(all_rows[0]))
        totals = {m: sum(x[m] for x in all_rows) for m in measures}
        aggregate[k] = dict(
            questions=len(all_rows),
            papers=len(parts),
            total=totals,
            pooled={m: v / len(all_rows) for m, v in totals.items()},
            macro={
                m: float(np.mean([sum(x[m] for x in p) / len(p) for p in parts]))
                for m in measures
            },
        )
    return dict(papers=len(groups), questions=len(rows), methods=aggregate)


def contrasts(rows, name):
    groups = defaultdict(list)
    for r in rows:
        if name in r["methods"]:
            groups[r["id"]].append(r["methods"])
    n = len(groups)
    if not n:
        return {}
    ix = np.random.default_rng(s.SEED).integers(0, n, (10000, n))
    out = {}
    for k in SCORES if name == "bm25" else SCORES[:4]:

        def pair(g):
            return [v["match"][k] - v[name][k] for v in g]

        means = np.array([np.mean(pair(g)) for g in groups.values()])
        draws = means[ix].mean(1)
        all_pairs = np.array(
            list(chain.from_iterable(pair(g) for g in groups.values()))
        )
        out[k] = dict(
            papers=n,
            pairs=len(all_pairs),
            gains=int(sum(all_pairs > 0)),
            losses=int(sum(all_pairs < 0)),
            delta=float(means.mean()),
            ci=np.quantile(draws, [0.025, 0.975]).tolist(),
        )
    return out


def summary(rows):
    reports = {"all": aggregate(rows)}
    for k in ("available", "mapped", "reachable"):
        reports[k] = aggregate([x for x in rows if x[k]])
    hist = Counter(
        p["status"] for x in rows for r in x["annotation"] for p in r["audit"]
    )
    paired = {k: contrasts(rows, k) for k in ("bm25", "exchanged")}
    qualified = (
        reports["mapped"]["papers"] >= 24 and reports["available"]["papers"] >= 24
    )
    return dict(
        reports=reports,
        counts=dict(hist),
        paired=paired,
        seed=s.SEED,
        decision=dict(
            qualified=qualified,
            improved=qualified
            and all(bool(r) and r["hit5"]["ci"][0] > 0 for r in paired.values()),
        ),
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.R / "grade.py",
        s.R / "mapping.py",
        s.R / "inputs.py",
        s.R / "emit.py",
        sc.R / "papers.py",
        sc.R / "grade.py",
        c.check(sc.ARCHIVE, sc.SOURCE),
        c.check(s.path("seal"), pin),
        c.check(ORIGINAL, PRIOR),
    )
    release = checked(pin)
    maps = c.rows(s.W / MAP, frames(release))
    rows = list(ledger(release, maps))
    assert len(rows) == 148 and len({v["id"] for v in rows}) == 44
    audit = c.rows(s.W / GRADES, rows)
    s.finish(
        "result", t, b, seal=pin, files={MAP: maps, GRADES: audit}, **summary(rows)
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
