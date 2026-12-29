"""Attach development labels only after whole-cohort pixel verification."""

import sys
from collections import Counter
from zipfile import ZipFile
import numpy as np
from research.document_eye import atlas, correspond, evidence, grade as scoring
from equisymbol.document_eye import neighbors as n
from . import study as h, write as w
from .study import z, c

GRADE = "grades.gz"
MODES = dict(
    isolated="original",
    page="original",
    context="original",
    rotated="original",
    reread="revisit",
    revisited_isolated="revisit",
    other_q="exchange_q",
    other_p="exchange_p",
)
OPTICS = ("first", "near", "wrong", "covered")
COMPARISONS = {
    "context": ("isolated", "page", "rotated"),
    "reread": ("isolated", "context", "revisited_isolated", "other_q", "other_p"),
}


def inputs(pin):
    seal = h.read("seal", pin)
    assert seal["verified"]
    release = h.read("write", seal["write"])
    assert (
        release["reservation"] == seal["reservation"]
        and release["files"] == seal["files"]
    )
    for name in seal["files"]:
        h.file(release, name)
    source, units = h.sources(seal["reservation"])
    assert len(units) == release["n"]
    assert (
        seal["checked"]["paths"] == 4 * len(units)
        and seal["checked"]["spellings"] == len(units) * 8
    )
    return release, source, units


def optical(data, unit, target):
    known = target[atlas.valid(target, *unit["size"])]
    loc = correspond.align(data["coords"], known)
    y = np.full(len(loc), -1, dtype=np.int32)
    take = loc >= 0
    y[take] = known[loc[take], 4].astype(int)
    membership = np.zeros(len(y), bool)
    membership[take] = known[loc[take], 5].astype(bool)
    valid = y >= 0
    raw = data["mark"]
    first = valid & (raw[:, 0] == y)
    near = valid & (n.winners(data["corrected"]) == y)
    wrong = valid & (n.winners(n.reweight(raw, data["displaced"])) == y)
    covered = (raw[:, :5] == y[:, None]).any(1) & valid
    counts = dict(
        sites=int(len(y)),
        required=int(target[:, 5].sum()),
        matched=int(take.sum()),
        available=int(membership.sum()),
        labels=int(valid.sum()),
        first=int(first.sum()),
        near=int(near.sum()),
        wrong=int(wrong.sum()),
        covered=int(covered.sum()),
        fixed=int((near & ~first).sum()),
        broken=int((first & ~near).sum()),
        changed=int((valid & (raw[:, 0] != n.winners(data["corrected"]))).sum()),
    )
    return membership, counts


def evaluate(release, source, units):
    labels, _ = atlas.names()
    targets = scoring.truth(source, units)
    records = h.rows(release, w.LEDGER)
    with ZipFile(h.file(release, w.CROPS)) as fh:
        for i, (u, record) in enumerate(zip(units, records, strict=True)):
            assert i == record["index"] and u["sha"] == record["source"]
            page, checksum = evidence.load(fh, i)
            assert checksum == record["arrays"]
            doc = targets[i]
            target = atlas.sites(labels, doc)
            surface = "".join(doc["answer"])
            matched, census = optical(page, u, target)
            grades = {}
            for name in w.ARMS:
                selection = record["delivered"][MODES[name]]
                sites = selection["sites"]
                pred = record["readings"][name]
                assert (selection["stop"] == "complete") == bool(sites) == bool(pred)
                correct = int(matched[sites].sum()) if name != "other_p" else 0
                grades[name] = scoring.evaluate(
                    pred, surface, correct, len(sites), census["required"]
                )
            yield dict(
                index=i,
                source=u["sha"],
                target=c.digest(surface),
                length=len(scoring.normalize(surface)),
                parts=len(doc["answer"]),
                optical=census,
                grades=grades,
            )


def compare(x, y, draw):
    delta = x - y
    lo, hi = np.percentile(delta[draw].mean(1), [2.5, 97.5])
    return dict(
        gain=float(delta.mean()),
        low=float(lo),
        high=float(hi),
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
    )


def summarize(rows):
    position = [r["optical"] for r in rows if r["optical"]["labels"]]
    pooled = sum((Counter(r["optical"]) for r in rows), Counter())
    for k in rows[0]["optical"]:
        pooled.setdefault(k, 0)
    signals = {k: np.array([v[k] / v["labels"] for v in position]) for k in OPTICS}
    n = len(rows)

    def draw(m):
        return np.random.Generator(np.random.PCG64(h.SEED)).integers(0, m, (10000, m))

    trials = draw(len(position))
    optical = dict(
        totals=dict(pooled),
        unlabeled=n - len(position),
        mean={k: float(v.mean()) for k, v in signals.items()},
        contrast={
            k: compare(signals["near"], signals[k], trials) for k in ("first", "wrong")
        },
    )
    stats = {
        k: {
            m: np.array([r["grades"][k][m] for r in rows], dtype=float)
            for m in scoring.METRICS
        }
        for k in w.ARMS
    }
    means = {
        k: dict(
            **{m: float(v.mean()) for m, v in scores.items()},
            exact=int(scores["normalized"].sum()),
            literal_count=int(scores["literal"].sum()),
            cells=sum(r["grades"][k]["sites"] for r in rows),
        )
        for k, scores in stats.items()
    }
    trials = draw(n)
    contrast = {
        k: {
            a: {m: compare(stats[k][m], stats[a][m], trials) for m in scoring.METRICS}
            for a in others
        }
        for k, others in COMPARISONS.items()
    }
    recognize = all(x["low"] > 0 for x in optical["contrast"].values())
    transcribe = recognize and all(
        contrast["context"][k]["lcs"]["low"] > 0 for k in ("isolated", "page")
    )
    reread = all(
        contrast["reread"][k]["lcs"]["low"] > 0
        for k in ("isolated", "context", "other_q", "other_p")
    )
    choice = dict(
        recognize=recognize,
        transcribe=transcribe,
        reread=reread and means["reread"]["exact"] >= means["isolated"]["exact"],
    )
    return dict(n=n, optical=optical, means=means, contrast=contrast, decision=choice)


def contract():
    return [
        h.R / "grade.py",
        h.path("seal"),
        h.path("write"),
        z.R / "grade.py",
        z.R / "correspond.py",
        z.R / "raw.py",
        *w.contract(),
    ]


def main(pin):
    ts, b = h.start("result", *contract())
    release, source, units = inputs(pin)
    graded = list(evaluate(release, source, units))
    stats = summarize(graded)
    files = {GRADE: c.rows(h.W / GRADE, graded)}
    print(stats["decision"], stats["optical"], flush=True)
    h.publish("result", ts, b, seal=pin, files=files, **stats)


if __name__ == "__main__":
    main(*sys.argv[1:])
