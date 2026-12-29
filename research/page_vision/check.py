"""Recount geometry, literal and ordered answers and paired decisions independently."""

from zipfile import ZipFile
import sys
import numpy as np
from research.document_eye import atlas, recount, evidence
from . import study as h, grade as g, write as w
from .study import z, c


def validate(reader, source, name, rows, units):
    refs = g.scoring.truth(source, units)
    table, _ = atlas.names()
    stats = []
    max_gap = 0.0
    with ZipFile(h.file(reader, w.photos(name))) as archive:
        for i, (u, output, r) in enumerate(
            zip(units, h.rows(reader, w.ledger(name)), rows, strict=True)
        ):
            p, digest = evidence.load(archive, i)
            assert (
                digest == output["arrays"]
                and r["source"] == u["sha"] == output["source"]
                and i == r["index"]
            )
            ref = refs[i]
            text = "".join(ref["answer"])
            assert c.digest(text) == r["reference"]
            b, n, _ = recount.boxes(ref, table, u["size"])
            near = recount.pairing(p["coords"].astype("d"), b)
            found = np.flatnonzero(near >= 0)
            reference = b[near[found]]
            answer = frozenset(found[reference[:, 5] > 0])
            keep = reference[:, 4] >= 0
            y = reference[keep, 4].astype(int)
            lookup = found[keep]
            assert r["details"] == dict(
                sites=len(near),
                matched=len(found),
                known=len(lookup),
                required=n,
                available=len(answer),
            )
            top0 = p["mark"][lookup, 0].astype(int)
            pass0 = (p["mark"][lookup, :5] == y[:, None]).any(1)
            for arm in w.CAMERAS:
                marks = p[arm][lookup]
                ids = marks[:, :5].astype(int)
                # Select the first index attaining the greatest mass, retaining stored order.
                chosen = (
                    marks[:, 5:10] == marks[:, 5:10].max(1, keepdims=True)
                ).argmax(1)
                top = ids[np.arange(len(y)), chosen]
                cover = (ids == y[:, None]).any(1)
                ok = top == y
                counts = [
                    ok,
                    cover,
                    top != top0,
                    ok & (top0 != y),
                    ~ok & (top0 == y),
                    ok & ~pass0,
                    ~cover & pass0,
                    cover & ~pass0,
                    ok & (reference[keep, 5] > 0),
                ]
                assert (
                    dict(
                        zip(
                            "first five change gain lost outside missed promoted answer".split(),
                            map(np.count_nonzero, counts),
                            strict=True,
                        )
                    )
                    == r["cameras"][arm]
                )
            for k, action in output["delivered"].items():
                gap = recount.independent(p[k + "_field"], "grid", action["sites"])
                max_gap = max(gap, max_gap)
            for method, val in r["grades"].items():
                action = {"other_q": "exchange_q", "other_p": "exchange_p"}.get(
                    method, method[5:] if method.startswith("move_") else "mark"
                )
                release = output["delivered"][action]
                places = release["sites"]
                hit = 0 if action == "exchange_p" else len(set(places) & answer)
                grade = recount.numbers(
                    output["readings"][method], text, places, n, hit
                )
                del grade["runs"]
                assert (
                    dict(grade, frame=release["identity"], stop=release["stop"]) == val
                )
            stats.append(len(r["grades"]))
    return dict(records=sum(stats), maximum=float(max_gap), photos=len(stats))


def verify(block, rows, section):
    is_eye = section == "cameras"
    choices = [d for d in rows if not is_eye or d["details"]["known"] > 0]
    n = len(choices)
    assert n == block["n"] and len(rows) == block["total"]
    rng = np.random.default_rng(512311)
    index = rng.integers(0, n, size=(10000, n))
    max_gap = 0.0
    vectors = {}
    for model, summary in block["mean"].items():
        if is_eye:
            for field, total in block["sum"][model].items():
                assert sum(r[section][model][field] for r in rows) == total
        else:
            for field, total in block["count"][model].items():
                assert sum(r[section][model][field] for r in rows) == total
        for field, value in summary.items():
            v = np.array(
                [
                    d[section][model][field]
                    / (d["details"]["known"] if is_eye else 1.0)
                    for d in choices
                ]
            )
            max_gap = max(max_gap, abs(v.mean() - value))
            vectors[model, field] = v
    count = 0
    for first, comparisons in block["paired"].items():
        for second, items in comparisons.items():
            for key, saved in items.items():
                delta = vectors[first, key] - vectors[second, key]
                assert int(np.count_nonzero(delta > 1e-12)) == saved["gain"]
                assert int(np.count_nonzero(delta < -1e-12)) == saved["loss"]
                lo, hi = np.percentile(delta[index].mean(1), (2.5, 97.5))
                max_gap = max(
                    max_gap,
                    abs(lo - saved["low"]),
                    abs(hi - saved["high"]),
                    abs(delta.mean() - saved["mean"]),
                )
                count += 1
    assert max_gap < 1e-12
    return dict(intervals=count, drift=float(max_gap))


def main(pin):
    tick, b = h.start("check", h.R / "check.py", h.path("result"), z.R / "recount.py")
    result = h.record("result", pin)
    release, doc, groups = g.inputs(result["seal"])
    records = list(h.rows(result, g.GRADES))
    assert len(records) == sum(doc["n"])
    panels = {}
    for name, (units, _) in groups.items():
        values = result["panels"][name]
        cases = [r for r in records if r["panel"] == name]
        panels[name] = dict(
            check=validate(release, doc, name, cases, units),
            answer=verify(values["answers"], cases, "grades"),
            optics=verify(values["vision"], cases, "cameras"),
        )
        print(name, panels[name], flush=True)
    positives = []
    for panel in ("screen", "neighbors"):
        v = result["panels"][panel]
        x, y = v["answers"]["paired"], v["vision"]["paired"]

        def wins(a, b):
            return x[a][b]["lcs"]["low"] > 0

        read = all(
            wins("predict", arm) and x["predict"][arm]["normalized"]["mean"] >= -0.01
            for arm in ("page", "isolated")
        )
        change = (
            min(x["move_predict"]["predict"][k]["low"] for k in ("lcs", "address")) > 0
        )
        agreement = (
            min(
                x["code"]["predict"]["lcs"]["low"], y["code"]["predict"]["first"]["low"]
            )
            > -0.01
        )
        decisions = dict(
            transcribe=read,
            relocate=change,
            predict=wins("predict", "context"),
            context=wins("context", "local"),
            code_quality=agreement,
        )
        assert decisions == result["decision"]["panel"][panel]
        positives.append({k for k, v in decisions.items() if v})
    same = positives[0] & positives[1]
    if {"relocate", "transcribe"} <= same:
        same.add("change_selection")
    assert not result["storage"]["saves"]
    assert same == {k for k, v in result["decision"]["overall"].items() if v}
    h.finish(
        "check",
        tick,
        b,
        result=pin,
        panels=panels,
        positive=sorted(same),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
