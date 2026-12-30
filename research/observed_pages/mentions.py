"""Secondary spelling audit of the closed collection. No inference."""

from collections import Counter
from statistics import median
import numpy as np
from . import result, study as s
from .study import c


def item(row, gold):
    answer = result.normalize(row["answer"])
    refs = {result.normalize(x) for x in gold} - {""}
    valid = bool(row["complete"] and row["marks"] > 0 and answer)
    exact = valid and answer in refs
    m = [r for r in refs if valid and r in answer]
    return dict(
        exact=int(exact),
        any=int(bool(m)),
        three=int(any(len(w) >= 3 for w in m)),
        only=int(bool(m) and not exact),
        characters=len(answer),
    )


def compare(cases, rows, refs, counts):
    groups = {k: [x["id"] for x in cases if x["dataset"] == k] for k, _, _ in s.KINDS}
    out = {}
    raw = {(r["id"], r["mode"], r["side"]): item(r, refs[r["id"]]) for r in rows}
    assert len(raw) == len(rows) == len(cases) * 12
    for name in (*groups, "pooled"):
        sets = list(groups.values()) if name == "pooled" else [groups[name]]
        members = [i for z in sets for i in z]
        indices = result.draw_offsets(sets)
        score = {}
        for k in s.METHODS:
            entry = {}
            columns = []
            for side in s.PICTURES:
                grp = [raw[i, k, side] for i in members]
                total = Counter()
                for v in grp:
                    total.update(v)
                assert total["exact"] == counts[name]["decisions"][k][side]["exact"]
                assert total["any"] == total["exact"] + total["only"]
                q = [v["characters"] for v in grp]
                entry[side] = dict(total, median=median(q), n=len(q))
                columns.append(np.array([[r["any"], r["three"]] for r in grp]))
            entry["change"] = result.interval(columns[0] - columns[1], indices)
            score[k] = entry
        out[name] = score
    return out


def run():
    t, b = s.begin(
        "mentions",
        s.path("result"),
        s.path("client"),
        s.path("audit"),
        s.path("reserve"),
        s.R / "result.py",
    )
    a = s.read(
        "audit", "fbd345b265e452d150e894f4ef5ca3504a10242a93621d07568f092d56299a78"
    )
    r = s.read("result", a["result"])
    assert a["verified"] and a["responses"] == 1920 and a["queries"] == 160
    assert (
        a["result"]
        == "e39699e82115655492832d46d25e51b46fdb41a5a4f5a331c3451d8e22adcbe9"
    )
    inputs = c.read(s.path("client"), r["client"])
    enrolled = s.read("reserve", inputs["reservation"])
    cases, _ = s.inputs(enrolled)
    name = next(iter(inputs["files"]))
    rows = list(c.consume(s.W / name, inputs["files"][name]))
    assert len(rows) == 1920
    for src, row in zip(s.plan(cases), rows, strict=True):
        assert all(row[k] == v for k, v in src.items())
    refs = result.references(cases)
    assert len(refs) == len(cases) == 160
    stats = compare(cases, rows, refs, r["summary"])
    s.finish(
        "mentions", t, b, result=a["result"], secondary=True, summary=stats, seed=s.SEED
    )


if __name__ == "__main__":
    run()
