"""Recount from actual glyph packets, with a separate bit-vector edit algorithm."""

from collections import Counter, defaultdict
from math import fsum, isclose
import sys
import unicodedata
from zipfile import ZipFile

import numpy as np

from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from research.ink_pressure.check import row_values, location
from research.stream_camera import seal as packets
from . import emit as p, study as s, grade as g
from .study import c


def distance(a, b):
    """Edit distance with one bit per reference character (Myers 1999)."""
    if not a:
        return len(b)
    match = defaultdict(int)
    for j, ch in enumerate(a):
        match[ch] |= 1 << j
    high = 1 << (len(a) - 1)
    prev, neg, cost = -1, 0, len(a)
    for ch in b:
        bits = match[ch]
        v = bits | neg
        h = (((bits & prev) + prev) ^ prev) | bits
        plus = neg | ~(h | prev)
        minus = prev & h
        cost += int(bool(plus & high)) - int(bool(minus & high))
        plus = (plus << 1) | 1
        prev = (minus << 1) | ~(v | plus)
        neg = plus & v
    return cost


def normal(text):
    return [
        ch
        for ch in unicodedata.normalize("NFKC", text).casefold()
        if ch.isalnum() or ord(ch) == 65532
    ]


def chars(check, expected, field):
    ref = normal(expected)
    if field is None:
        return len(ref), len(ref)
    actual = Carrier.receive(lexicon(), check(field["tape"]["sha"]))
    chars = normal("".join(ch or "\ufffc" for ch in actual.characters))
    return distance(ref, chars), len(ref)


def recount(record, closure):
    saved = s.rows(record, g.LOG)
    pop = s.read("population", closure["population"])
    docs, labels = g.material(pop)
    seen = defaultdict(dict)
    events = defaultdict(dict)
    n = 0
    reading = s.read("read", closure["read"])
    bank = packets.bank()
    with ZipFile(s.file(reading, p.ZIP)) as z:
        check = packets.Packets(z)
        logs = s.rows(reading, p.LOG)
        for kind, displaced, index, req in p.schedule(pop):
            local = {}
            for _ in range(3):
                log = next(logs)
                check.run(req, log, bank)
                row = next(saved)
                i, arm, view = log["position"], log["method"], log["view"]
                assert (kind, displaced, index) == (
                    log["group"],
                    log["displaced"],
                    log["read"],
                )
                assert (kind, arm, view, i) == (
                    row["group"],
                    row["mode"],
                    row["view"],
                    row["i"],
                )
                doc = docs[i]
                assert doc["id"] == row["id"] == log["id"]
                places = None
                if kind == "intact":
                    places = g.reserve.paper.centres(
                        doc["passage"], view.split("_")[0]
                    )["boxes"]
                terms = labels[doc["id"]]["targets"]
                v, hits = row_values(log, doc, terms, places)
                printed = [docs[index]["passage"], *doc["questions"]]
                costs = []
                local[arm] = []
                for fld, zref, original in zip(
                    log["fields"], row["fields"], printed, strict=True
                ):
                    count, length = chars(check, original, fld)
                    assert (count, length) == (zref["edits"], zref["marks"])
                    local[arm].append(
                        (None, None)
                        if fld is None
                        else (check.check(fld, "tape", False), fld["boxes"])
                    )
                    costs.append([count, length])
                num, den = map(sum, zip(*costs, strict=True))
                assert (num, den) == (row["edits"], row["marks"])
                v[5] = -num / den
                assert hits == [k["exact"] for k in row["events"]]
                assert bool(v[1]) == row["both"]
                assert isclose(
                    v[2], sum(k["f1"] for k in row["events"]) / 2, abs_tol=1e-13
                )
                for k, m in [("answer", "replies"), ("original", "originals")]:
                    assert [ev.get(k, {}).get("sha") for ev in log["events"]] == row[m]
                if places:
                    for k, a in enumerate(log["events"]):
                        assert location(a, doc["passage"], terms[k], places) == (
                            row["placed"][k],
                            row["legacy"][k],
                        )
                key = kind, arm
                assert (i, view) not in seen[key]
                seen[key][i, view] = v
                events[key][i, view] = (
                    hits,
                    row["placed"],
                    costs,
                    [v["changes"] for v in row["fields"]],
                )
                n += 1
            assert set(local) == set(s.SESSIONS)
            for arm, table in local.items():
                for j, ((a, left), (b, right)) in enumerate(
                    zip(local["local"], table, strict=True)
                ):
                    assert left == right
                    flips = (
                        0
                        if a is None
                        else sum(x != y for x, y in zip(a.cells, b.cells, strict=True))
                    )
                    assert events[kind, arm][i, view][3][j] == flips
        assert next(logs, None) is None and next(saved, None) is None
        assert n == record["sessions"] == check.n["sessions"]
        assert check.n["answered_pixels"] == closure["totals"]["answered_pixels"]
        assert check.keys == set(z.namelist())
    compare(events, record)
    return seen


def compare(events, record):
    for (kind, arm), records in events.items():
        summary = record["summary"][kind][arm]
        for face in [None, *summary["views"]]:
            use = [i for i in records if not face or i[1] == face]
            group = summary["all"] if face is None else summary["views"][face]
            for fld, j in (("page", [0]), ("question", [1, 2])):
                stat = group["fields"][fld]
                counts = np.array([records[i][2][k] for i in use for k in j]).sum(0)
                assert list(counts) == [stat["edits"], stat["marks"]]
                assert sum(records[i][3][k] for i in use for k in j) == stat["changes"]
            for key, t in record["differences"][kind].items():
                a, b = key.split("_vs_")
                if a != arm:
                    continue
                other = events["other", arm] if b == "other" else events[kind, b]
                row = t["all"] if face is None else t["views"][face]
                for axis, prefix in ((0, ""), (1, "located_")):
                    if prefix and "located" not in row:
                        continue
                    diff = Counter(
                        int(x) - int(y)
                        for i in use
                        for x, y in zip(records[i][axis], other[i][axis], strict=True)
                    )
                    assert [diff[1], diff[-1]] == [
                        row[prefix + k] for k in ("gains", "losses")
                    ]
                for fld, j in (("page", [0]), ("question", [1, 2]), ("both", range(3))):
                    bins = Counter(
                        other[i][2][k][0] - records[i][2][k][0] for i in use for k in j
                    )
                    assert row[fld + "_edits"] == dict(
                        fewer=sum(v for z, v in bins.items() if z > 0),
                        more=sum(v for z, v in bins.items() if z < 0),
                        tied=bins[0],
                        added=-sum(z * v for z, v in bins.items() if z < 0),
                        removed=sum(z * v for z, v in bins.items() if z > 0),
                    )


def aggregate(group, which, seen):
    grouped = defaultdict(list)
    for (i, v), values in seen[group].items():
        if which is None or which == v:
            grouped[i].append(values)
    rows = [grouped[i] for i in sorted(grouped)]
    assert all(len(part) == len(rows[0]) for part in rows)
    return np.array(rows).mean(1), 2 * len(rows[0])


def replay(seen, record):
    n = 0
    error = 0
    for (group, method), data in seen.items():
        summaries = record["summary"][group][method]
        for face in [None, *summaries["views"]]:
            values, k = aggregate((group, method), face, seen)
            info = summaries["all"] if face is None else summaries["views"][face]
            assert k * len(values) == info["answers"]
            assert round(values[:, 0].sum() * k) == info["hits"]
            assert round(values[:, 1].sum() * k / 2) == info["pairs"]
            assert round(values[:, 3].sum() * k) == info["completed"]
            if info["located"] is not None:
                assert round(values[:, 6].sum() * k) == info["located"]
                assert round(values[:, 7].sum() * k) == info["old_location"]
            for name, by_face in record["differences"][group].items():
                left, right = name.split("_vs_")
                if left != method:
                    continue
                ctrl = ("other", method) if right == "other" else (group, right)
                assert set(seen[ctrl]) == set(data)
                delta = values - aggregate(ctrl, face, seen)[0]
                bench = by_face["all"] if face is None else by_face["views"][face]
                size = len(delta)
                rng = np.random.Generator(np.random.PCG64(s.SEED))
                draws = rng.choice(size, (10000, size), replace=True)
                for j, col in enumerate(g.COLUMNS):
                    if col not in bench:
                        assert j >= 6 and (right == "other" or info["located"] is None)
                        continue
                    points = delta[:, j]
                    avg = fsum(points) / size
                    ci = np.quantile(points[draws].mean(1), [0.025, 0.975])
                    error = max(
                        error,
                        max(
                            abs(x - y)
                            for x, y in zip([avg, *ci], bench[col], strict=True)
                        ),
                    )
                    n += 1
    assert n > 0 and error < 1e-12
    return n, error


def approve(report):
    changes = report["differences"]["intact"]
    candidates = [changes["shared_vs_" + name]["all"] for name in ("shift", "local")]
    original = changes["shared_vs_local"]["views"].values()
    read = (
        min(r["edit_reduction"][1] for r in candidates) > 0
        and min(v["edit_reduction"][0] for v in original) >= 0
    )
    answers = (
        min(r[k][1] for r in candidates for k in ("exact", "located")) > 0
        and changes["shared_vs_other"]["all"]["exact"][1] > 0
    )
    transfer = read and answers and min(v["exact"][0] for v in original) > 0
    assert [read, answers, transfer] == [
        report["decision"][k] for k in ("read", "answer", "pending")
    ]
    return transfer


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "grade.py",
        s.R / "check.py",
        "research/two_sided_ink/check.py",
        s.ph.R / "check.py",
        c.check(s.path("result"), pin),
    )
    report = s.read("result", pin)
    closure = s.read("freeze", report["freeze"])
    seen = recount(report, closure)
    estimates, error = replay(seen, report)
    s.finish(
        "check",
        t,
        b,
        result=pin,
        application=approve(report),
        max_difference=error,
        sessions=sum(map(len, seen.values())),
        estimates=estimates,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
