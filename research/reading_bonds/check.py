"""Rebuild assignments by geometric sweep. Recompute conditional log masses and paired tests."""

from zipfile import ZipFile
import sys
import numpy as np
from research.document_eye import recount, evidence, atlas
from . import grade as g, study as s, write as w
from .study import c, photos


def conditional(a, mask, broken):
    # Compute the four events directly, conditioning on the observed preceding event.
    eps = 1 / 16384
    p = eps + (1 - 2 * eps) * a[:, 0].astype("d")
    marginal = np.where(mask, p, 1 - p)
    before, after = p[:-1], p[1:]
    share = np.select(
        (mask[1:] & mask[:-1], ~mask[1:] & ~mask[:-1], mask[1:]),
        (
            np.minimum(before, after),
            1 - np.maximum(before, after),
            np.maximum(after - before, 0),
        ),
        np.maximum(before - after, 0),
    )
    r = 0 if broken else a[1:, -1].astype("d")
    pair = (1 - r) * marginal[1:] * marginal[:-1] + r * share
    total = np.log(marginal[0]) + np.log(pair / marginal[:-1]).sum()
    return float(-total / len(a))


def compare(old, roster, panel, units, doc, rows):
    refs = g.scoring.truth(roster, units)
    names, _ = atlas.names()
    deltas = [0.0]
    with ZipFile(photos.file(old, w.pv.photos(panel))) as photoset, ZipFile(
        s.file(doc, w.album(panel))
    ) as archive:
        streams = zip(
            units,
            rows,
            s.rows(doc, w.table(panel)),
            photos.rows(old, w.pv.ledger(panel)),
            strict=True,
        )
        for i, (unit, item, record, photo) in enumerate(streams):
            assert i == item["index"] == record["index"] == photo["index"]
            assert item["source"] == unit["sha"] == photo["source"] == record["source"]
            ref = refs[i]
            target = "".join(ref["answer"])
            assert c.digest(target) == item["reference"]
            boxes, n, _ = recount.boxes(ref, names, unit["size"])
            feats, k = evidence.load(photoset, i)
            values, d = evidence.load(archive, i)
            assert d == record["arrays"] and k == photo["arrays"]
            link = recount.pairing(feats["coords"].astype("d"), boxes)
            found = np.flatnonzero(link >= 0)
            label = boxes[link[found]]
            match = np.zeros(len(link), bool)
            match[found] = label[:, 5].astype(bool)
            assert item["details"] == dict(
                required=n,
                known=np.count_nonzero(label[:, 4] >= 0),
                matched=len(found),
                available=int(match.sum()),
                sites=len(link),
            )
            for key, output in record["outputs"].items():
                report = item["grades"][key]
                a = output["sites"]
                ok = 0 if key == "other_p" else int(match[a].sum())
                assert bool(report["complete"]) == bool(a) and report["sites"] == len(a)
                for eye, text in output["readings"].items():
                    test = recount.numbers(text, target, a, n, ok)
                    assert test.pop("runs") == report["runs"]
                    assert test == report[eye]
            for key in ("independent", "coupled", "broken", "other_q"):
                x = values[key if key != "broken" else "coupled"]
                assert (key in item["path_nats"]) == bool(len(x))
                if len(x):
                    assert len(match) == len(x)
                    value = conditional(x, match, key == "broken")
                    deltas.append(abs(value - item["path_nats"][key]))
    assert max(deltas) < 1e-11 and len(rows) == len(units)
    return dict(
        n=len(rows),
        scores=2 * len(w.MODES) * len(rows),
        nats=len(deltas) - 1,
        maximum=max(deltas),
    )


def intervals(report, rows):
    n = len(rows)
    assert n == report["n"]
    generator = np.random.default_rng(612337)
    weight = np.empty((10000, n), float)
    for i in range(10000):
        weight[i] = np.bincount(generator.integers(0, n, n), minlength=n)
    maxgap = 0.0
    for eye in ("mark", "predict"):
        m = report[eye]
        for key, avg in m["mean"].items():
            for metric, f in avg.items():
                val = [x["grades"][key][eye][metric] for x in rows]
                assert abs(sum(val) / n - f) < 1e-12
        for key, parts in m["versus"].items():
            for metric, v in parts.items():
                delta = np.array(
                    [
                        x["grades"]["coupled"][eye][metric]
                        - x["grades"][key][eye][metric]
                        for x in rows
                    ]
                )
                ci = weight @ delta / n
                lo, hi = np.percentile(ci, (2.5, 97.5))
                maxgap = max(
                    maxgap,
                    abs(lo - v["low"]),
                    abs(hi - v["high"]),
                    abs(sum(delta) / n - v["mean"]),
                )
                assert (v["wins"], v["losses"]) == (
                    (delta > 0).sum(),
                    (delta < 0).sum(),
                )
    assert maxgap < 1e-12
    return float(maxgap)


def main(pin):
    t, b = s.start(
        "check", s.R / "check.py", s.z.R / "recount.py", s.path("result"), *g.files()
    )
    rec = s.read("result", pin)
    old, roster, panels, doc = g.closure(rec["seal"])
    rows = list(s.rows(rec, g.ITEMS))
    result = {}
    for name, (units, _) in panels.items():
        group = [r for r in rows if r["panel"] == name]
        report = rec["panels"][name]
        result[name] = compare(old, roster, name, units, doc, group)
        result[name]["interval_drift"] = intervals(report, group)
        if name in ("screen", "neighbors"):
            d = report["mark"]["versus"]

            def read(key, metric):
                return d[key][metric]["low"] > 0

            accepted = read("predict", "address") and all(
                read(key, "lcs") for key in ("predict", "other_q", "other_p")
            )
            accepted = (
                accepted
                and report["mark"]["mean"]["coupled"]["normalized"] + 0.01
                >= report["mark"]["mean"]["predict"]["normalized"]
            )
            assert rec["decision"]["by_panel"][name] == dict(
                learning=read("independent", "address"),
                decoding=read("broken", "address"),
                deploy=accepted,
            )
        print(name, result[name], flush=True)
    assert sum(v["n"] for v in result.values()) == len(rows)
    for key in ("learning", "decoding", "deploy"):
        assert rec["decision"][key] == all(
            d[key] for d in (rec["decision"]["by_panel"].values())
        )
    s.finish(
        "check",
        t,
        b,
        result=pin,
        panels=result,
        decision=rec["decision"],
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
