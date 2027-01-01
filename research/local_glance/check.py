"""Recount individual paired credits and sample raw sessions, keeping fonts together."""

from itertools import zip_longest
from zipfile import ZipFile
import math
import sys
import numpy as np
from research.two_sided_ink.check import text_credits
from . import emit as p, grade as g, study as s
from .study import c


def located(raw, text, spans, points):
    if raw["stop"] != "complete" or raw["word"] is not None:
        return False
    chosen = {
        i
        for i, (x, y) in enumerate(points)
        if not text[i].isspace()
        and any(left <= x < r and t <= y < b for left, t, r, b in raw["boxes"])
    }
    if not chosen:
        return False
    for i, j in spans:
        want = {q for q in range(i, j) if not text[q].isspace()}
        shared = len(want.intersection(chosen))
        if (
            want
            and shared / len(want) >= 0.8
            and shared / len(chosen) >= 0.8
            and text_credits(raw["answer"]["text"], [text[i:j]], "zh")[0]
        ):
            return True
    return False


def estimates(pairs, summary, diff):
    tested = 0
    largest = 0
    agg = {}
    for group, n in p.GROUPS.items():
        for mode in p.MODES:
            by_id = {}
            for (key, method, index, view), row in pairs.items():
                if (key, method) != (group, mode):
                    continue
                u, v = row["events"]

                def avg(field):
                    return (u[field] + v[field]) / 2

                credit = [
                    avg("exact"),
                    int(u["exact"] and v["exact"]),
                    avg("f1"),
                    avg("delivered"),
                    avg("readable"),
                    row["edits"] / row["marks"],
                ]
                if row["placed"] is not None:
                    credit.append(sum(row["placed"]) / 2)
                by_id.setdefault(index, []).append(credit)
            assert len(by_id) == n and all(len(a) == 2 for a in by_id.values())
            values = np.array([by_id[i] for i in sorted(by_id)]).mean(axis=1)
            agg[group, mode] = values
            old = summary[group][mode]["all"]
            assert round(values[:, 0].sum() * 4) == old["hits"]
            assert round(values[:, 1].sum() * 2) == old["pairs"]
            assert round(values[:, 3].sum() * 4) == old["completed"]
            if values.shape[1] == 7:
                assert round(values[:, 6].sum() * 4) == old["located"]
    for group, n in p.GROUPS.items():
        rng = np.random.Generator(np.random.PCG64(s.SEED))
        sample = rng.choice(n, (10000, n), replace=True)
        for name in ["dense", "shift"] + (["displaced"] if group == "story" else []):
            a = agg[group, "look"]
            b = agg["displaced", "look"] if name == "displaced" else agg[group, name]
            k = min(a.shape[1], b.shape[1])
            offset = a[:, :k] - b[:, :k]
            offset[:, 5] *= -1
            for j, label in enumerate((*g.previous.NAMES, "located")[:k]):
                x = offset[:, j]
                values = [
                    math.fsum(x) / n,
                    *np.quantile(x[sample].mean(axis=1), [0.025, 0.975]),
                ]
                largest = max(
                    largest,
                    max(
                        abs(u - v)
                        for u, v in zip(values, diff[group][name][label], strict=True)
                    ),
                )
                tested += 1
    assert largest < 1e-12
    return tested, largest


def main(pin):
    t, b = s.start(
        "check",
        s.R / "check.py",
        s.R / "grade.py",
        s.prior.R / "check.py",
        c.check(s.path("result"), pin),
    )
    report = s.read("result", pin)
    closure = s.read("seal", report["seal"])
    read = s.read("read", closure["read"])
    records = g.previous.sources()
    pairs = {}
    total = 0
    addresses = 0
    with ZipFile(s.file(read, p.ZIP)) as z:
        for x, y in zip_longest(s.rows(read, p.LOG), s.rows(report, g.LOG)):
            key = (x["group"], x["method"], x["position"], x["view"])
            assert (
                key == (y["group"], y["mode"], y["i"], y["view"]) and key not in pairs
            )
            pairs[key] = y
            group = x["group"]
            docs, labels = records[int(group in ("story", "displaced", "transfer"))]
            doc = docs[y["i"]]
            assert doc["id"] == y["id"] == x["id"]
            text = doc["passage"]
            photo = x["events"][0].get("page") if y["events"][0]["delivered"] else None
            assert g.pixel.errors(photo, docs[x["read"]]["passage"], z) == (
                y["edits"],
                y["marks"],
            )
            spots = group in ("story", "stream", "transfer")
            assert spots == (y["placed"] is not None)
            if spots:
                face = y["view"].split("_")[0]
                layout = (
                    p.print_faces.centres(text, face)
                    if group == "transfer"
                    else g.previous.centres(text, face, group == "story")
                )
            for j, (r, a, targets) in enumerate(
                zip(x["events"], y["events"], labels[x["id"]]["targets"], strict=True)
            ):
                assert a["delivered"] == (r["stop"] == "complete")
                word = r["answer"]["text"] if a["delivered"] else None
                hit, f = text_credits(
                    word, [text[i:q] for i, q in targets], doc["key"][:2]
                )
                assert a["exact"] == hit and math.isclose(a["f1"], f, abs_tol=1e-14)
                if spots:
                    assert y["placed"][j] == located(r, text, targets, layout["boxes"])
                    addresses += 1
                total += 1
    assert total == p.SESSIONS * 2 and addresses == 12 * sum(
        p.GROUPS[k] for k in ("story", "stream", "transfer")
    )
    count, error = estimates(pairs, report["summary"], report["differences"])
    assert count == 84
    s.save(
        "check",
        t,
        b,
        result=pin,
        answers=total,
        addresses=addresses,
        intervals=count,
        max_drift=error,
        eligible=report["decision"]["pending_recount"],
        files={},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
