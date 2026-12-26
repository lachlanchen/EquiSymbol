"""A second count of answer pairs, interventions and every selected response."""

import sys
from research.ink_prediction import emit, study as old
from research.reading_rotation import recount as verify, study as rotation
from research.reading_gain import study as gain
from research.visual_dialogue import common as c
from research.writing_span import study as ws, recount as previous
from . import study as s, grade


def verdict(record):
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
    check = {
        k: table["ordered-" + name + "/" + view]["lower"] > v
        for table, name, k, view, v in pairs
    }
    check["exchange"] = p["ordered/photograph-replacement"]["lower"] > 0
    for key, task, bound in (
        ("book", "book", 0),
        ("en_zh", "wmt22/en-zh", -0.02),
        ("zh_en", "wmt22/zh-en", -0.02),
    ):
        check[key] = b[task]["paired"]["ordered-original/photograph"]["lower"] > bound
    other = record["controls"]["retention"]
    u = other["reading"]["paired"]["ordered-inventory/photograph"]
    a, b = [
        other["book"]["metrics"][k]["photograph"]["both"]
        for k in ("ordered", "inventory")
    ]
    return dict(
        conditions=check,
        passed=False not in check.values(),
        exact_reuse=True,
        ordered_edge=(min(u["upper"], u["lower"]) > 0 and b <= a),
        inventory_edge=(max(u["upper"], u["lower"]) < 0 and a <= b),
    )


def check(record, db):
    assert record["order"] == list(grade.ORDER) and record["control_order"] == list(
        grade.CONTROL
    )
    formal = verify.check(record, db, grade.ORDER, source=grade.ledger)
    ctrl = {}
    n = switches = 0
    for task, arms in db.items():
        item = ctrl[task] = {k: arms[k] for k in ("original", "line", "ordered")}
        index = item["inventory"] = {}
        for k, actual in arms["ordered"].items():
            a, b = actual["gate"]["line"] > 0.5, actual["gate"]["token"] > 0.5
            ref = arms[("original", "plane")[int(a)]][k]
            assert all(ref[f] == actual[f] for f in ("record", "packet", "marks"))
            index[k] = arms[("original", "plane")[int(b)]][k]
            n += 1
            switches += int(a != b)
    assert n == 13271 and switches == sum(
        z["difference"] for v in record["switches"].values() for z in v.values()
    )
    assert ctrl == grade.controls(db)
    other = record["controls"]
    extra = verify.check(
        other | dict(files=record["files"]), ctrl, grade.CONTROL, source=grade.ledger
    )
    txt = c.consume(grade.ledger("ink", "panel"), record["files"]["ink"]["panel"])
    feasible = previous.classes(txt, db[emit.RETENTION]["ordered"])
    assert feasible == record["opposite"] and record["decision"] == verdict(record)
    return dict(
        actual=formal,
        control=extra,
        branch_differences=0,
        switches=switches,
        feasibility=feasible,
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
        ws.R / "recount.py",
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
        counterfactual=13271,
        passed=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
