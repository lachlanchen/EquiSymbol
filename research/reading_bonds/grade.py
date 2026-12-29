"""Open the official labels after checking every original mark and sealed selection."""

from zipfile import ZipFile
import sys
import numpy as np
from equisymbol.document_eye import connected
from research.document_eye import atlas, evidence, grade as scoring
from research.page_vision import grade as vision
from . import study as s, write as w, seal
from .study import c, photos

READS = ("mark", "predict")
METRICS = ("address", "lcs", "normalized", "literal", "bag")
ITEMS = "items.jsonl.gz"


def files():
    return [
        s.R / "grade.py",
        s.path("seal"),
        *seal.files(),
        s.z.R / "grade.py",
        photos.R / "grade.py",
    ]


def closure(pin):
    stamp = s.read("seal", pin)
    assert stamp["verified"]
    doc = s.read("write", stamp["write"])
    assert doc["files"] == stamp["files"] and doc["reservation"] == s.ROSTER
    for name in doc["files"]:
        s.file(doc, name)
    old, roster, panels, _ = w.original(doc["seal"])
    for name, (units, _) in panels.items():
        assert stamp["panels"][name]["count"]["attempts"] == len(units) * len(w.MODES)
    return old, roster, panels, doc


def analyze(old, roster, panel, group, doc):
    units, _ = group
    ids, _ = atlas.names()
    targets = scoring.truth(roster, units)
    with ZipFile(s.file(doc, w.album(panel))) as album:
        stream = zip(
            w.inputs(old, panel, *group), s.rows(doc, w.table(panel)), strict=True
        )
        for (src, donor), trial in stream:
            i = src.index
            assert i == trial["index"] and trial["source"] == units[i]["sha"]
            fields, sha = evidence.load(album, i)
            assert sha == trial["arrays"]
            target = targets[i]
            aligned = atlas.sites(ids, target)
            hit, details, _ = vision.optical(src.data, units[i], aligned)
            text = "".join(target["answer"])
            grades = {}
            nll = {}
            for key in w.MODES:
                action = trial["outputs"][key]
                sites = action["sites"]
                assert action["page"] == (donor.index if key == "other_p" else i)
                credit = int(hit[sites].sum()) if i == action["page"] else 0
                shape = dict(
                    complete=int(action["stop"] == "complete"),
                    sites=len(sites),
                    runs=len(sites) - sum(y == x + 1 for x, y in zip(sites, sites[1:])),
                )
                assert shape["complete"] == int(bool(sites))
                grades[key] = dict(
                    shape,
                    **{
                        k: scoring.evaluate(
                            action["readings"][k],
                            text,
                            credit,
                            len(sites),
                            details["required"],
                        )
                        for k in READS
                    },
                )
                if key in ("independent", "coupled", "broken", "other_q"):
                    a = fields["coupled" if key == "broken" else key]
                    if len(a):
                        path = connected.law(a, break_links=key == "broken")
                        nll[key] = float(-path.log_terms(hit).sum() / len(hit))
            yield dict(
                panel=panel,
                index=i,
                source=trial["source"],
                reference=c.digest(text),
                details=details,
                grades=grades,
                path_nats=nll,
            )


def compare(data):
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    n = len(data)
    keep = rng.integers(n, size=(10000, n))
    total = {
        k: {
            m: sum(r["grades"][k][m] for r in data)
            for m in ("complete", "sites", "runs")
        }
        for k in w.MODES
    }
    paths = {}
    for arm in ("independent", "coupled", "broken", "other_q"):
        values = [r["path_nats"][arm] for r in data if arm in r["path_nats"]]
        paths[arm] = dict(
            n=len(values), mean=float(np.mean(values)) if values else None
        )
    report = {}
    for read in READS:
        scores = np.array(
            [
                [[r["grades"][k][read][m] for m in METRICS] for k in w.MODES]
                for r in data
            ],
            np.float64,
        )
        mean = {
            k: dict(zip(METRICS, scores[:, i].mean(0).tolist(), strict=True))
            for i, k in enumerate(w.MODES)
        }
        contrast = {}
        for j, k in enumerate(w.MODES):
            if k == "coupled":
                continue
            by = {}
            for m, metric in enumerate(METRICS):
                d = scores[:, w.MODES.index("coupled"), m] - scores[:, j, m]
                lo, hi = np.quantile(d[keep].mean(1), (0.025, 0.975))
                by[metric] = dict(
                    mean=float(d.mean()),
                    low=float(lo),
                    high=float(hi),
                    wins=int((d > 0).sum()),
                    losses=int((d < 0).sum()),
                )
            contrast[k] = by
        report[read] = dict(mean=mean, versus=contrast)
    return dict(n=n, path_nats=paths, totals=total, **report)


def tests(panels):
    gates = {}
    for name in ("screen", "neighbors"):
        d = panels[name]["mark"]["versus"]
        gates[name] = dict(
            learning=d["independent"]["address"]["low"] > 0,
            decoding=d["broken"]["address"]["low"] > 0,
            deploy=all(
                d[x][y]["low"] > 0
                for x, y in (
                    ("predict", "address"),
                    ("predict", "lcs"),
                    ("other_q", "lcs"),
                    ("other_p", "lcs"),
                )
            )
            and d["predict"]["normalized"]["mean"] >= -0.01,
        )
    return dict(
        by_panel=gates,
        **{
            k: all(g[k] for g in gates.values())
            for k in ("learning", "decoding", "deploy")
        },
    )


def main(pin):
    t, b = s.start("result", *files())
    old, roster, panels, doc = closure(pin)
    data = {}
    for panel, group in panels.items():
        data[panel] = list(analyze(old, roster, panel, group, doc))
        assert len(data[panel]) == len(group[0])
        print(panel, len(data[panel]), flush=True)
    summary = {k: compare(v) for k, v in data.items()}
    outcome = tests(summary)
    print(outcome, flush=True)
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        panels=summary,
        decision=outcome,
        seed=s.SEED,
        files={ITEMS: c.rows(s.W / ITEMS, [r for rows in data.values() for r in rows])},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
