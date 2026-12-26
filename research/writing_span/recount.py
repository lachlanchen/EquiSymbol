"""Recalculate the adaptive comparison and enumerate the two-question feasibility sets."""

from collections import Counter, defaultdict
import sys
from research.visual_dialogue import common as c
from research.ink_prediction import emit, study as old
from research.reading_rotation import recount as verify, study as rotation
from research.reading_gain import study as gain
from . import study as s, grade


def selected(data, mode):
    results = {}
    for key, rows in data.items():
        item = results[key] = {
            "original": rows["original"],
            "line": rows["line"],
            "print": {},
            "token": {},
        }
        for idx, value in rows["line"].items():
            flag = idx[1] in ("replacement", "photograph")
            assert idx[1] in ("typed", "replacement", "photograph")
            use = value["gate"]["token"] > 0.5
            item["print"][idx] = rows[("original", "plane")[int(flag)]][idx]
            item["token"][idx] = rows[("original", "plane")[int(use)]][idx]
    assert results == mode
    return results


def classes(groups, records):
    table = defaultdict(list)
    for i, q in enumerate(groups):
        if q["task"] in ("reading", "book"):
            original, _, plane, line = [
                q["scores"][k]["photograph"]["exact"] for k in old.ARMS
            ]
            x = records[i, "photograph"]["gate"]["line"]
            table[q["task"], q["family"]].append(
                ([int(original), int(plane)], x, int(line))
            )
    out = defaultdict(Counter)
    for (task, _), p in table.items():
        ((a, x, c0), (b, y, c1)) = p
        obs = out[task]
        obs["pairs"] += 1
        obs["solved"] += c0 * c1
        obs["static"] += max(a[0] * b[0], a[1] * b[1])
        if not (any(a) and any(b)):
            continue
        obs["reachable"] += 1
        possible = [min(x, y) - 1, x, y]
        # At tied scores neither asymmetric assignment is available.
        hit = any(a[int(x > t)] * b[int(y > t)] for t in possible)
        opposed = not any(v and w for v, w in zip(a, b, strict=True))
        obs["opposed"] += int(opposed)
        obs["opposed_solved"] += int(opposed) * c0 * c1
        obs["one_threshold"] += int(hit)
        obs["order_conflict"] += int(not hit)
    return dict(out)


def check(record, db):
    assert record["order"] == list(grade.ORDER) and record["control_order"] == list(
        grade.CONTROL
    )
    formal = verify.check(record, db, grade.ORDER, source=grade.ledger)
    ctrl = selected(db, grade.controls(db))
    other = record["controls"]
    extra = verify.check(
        other | dict(files=record["files"]), ctrl, grade.CONTROL, source=grade.ledger
    )
    txt = c.consume(grade.ledger("ink", "panel"), record["files"]["ink"]["panel"])
    observed = classes(txt, db[emit.RETENTION]["line"])
    assert observed == record["opposite"]
    cues = 0
    for group, v in db.items():
        for i, current in v["line"].items():
            ref = v["original" if current["gate"]["line"] <= 0.5 else "plane"][i]
            cues += int(
                any(ref[f] != current[f] for f in ["marks", "packet", "record"])
            )
        assert grade.repeat_branch(v) == record["agreement"][group]
    a = record["transfer"]["paired"]
    b = record["retention"]
    p = b["reading"]["paired"]
    pairs = [
        (a, "original", "photo", "photograph", 0),
        (a, "original", "typed", "typed", -0.01),
        (p, "original", "reading", "photograph", 0),
        (p, "ink", "ink_pair", "photograph", -0.06),
        (a, "ink", "ink_photo", "photograph", -0.01),
    ]
    tests = {
        k: table["line-" + name + "/" + view]["lower"] > threshold
        for table, name, k, view, threshold in pairs
    }
    tests["exchange"] = p["line/photograph-replacement"]["lower"] > 0
    for name, title, v0 in (
        ("book", "book", 0),
        ("en_zh", "wmt22/en-zh", -0.02),
        ("zh_en", "wmt22/zh-en", -0.02),
    ):
        tests[name] = b[title]["paired"]["line-original/photograph"]["lower"] > v0
    comp = [
        item["paired"]["line-token/photograph"]
        for item in [other["transfer"], other["retention"]["reading"]]
    ]
    assert record["decision"] == dict(
        conditions=tests,
        passed=False not in tests.values(),
        exact_reuse=cues == 0,
        physical_edge=not cues and min(x["lower"] for x in comp) > 0,
        token_edge=not cues and max(x["upper"] for x in comp) < 0,
    )
    return dict(
        actual=formal, control=extra, branch_differences=cues, feasibility=observed
    )


def main(pin):
    t = s.begin("recount")
    record = s.read("result", pin)
    closed, db = grade.authenticate(record["sealed"])
    assert record["fit"] == closed["fit"]
    details = check(record, db)
    bound = record["bindings"] | s.bind(
        s.path("result"),
        s.R / "recount.py",
        rotation.R / "recount.py",
        gain.R / "recount.py",
        old.R / "recount.py",
        c.R / "controls.py",
    )
    s.publish(
        "recount",
        t,
        bound,
        result=pin,
        verification=details,
        actual=13271,
        counterfactual=26542,
        passed=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
