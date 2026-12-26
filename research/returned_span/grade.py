"""Grade complete generated answers and one exact branch-replay control."""

from contextlib import ExitStack
from collections import Counter, defaultdict
import sys
from research.ink_prediction import emit, study as old, sources, assess
from research.visual_dialogue import common as c, grade as vg
from research.reading_rotation import grade as common, study as rot
from research.writing_span import study as ws, grade as prior
from . import study as s, seal

ORDER = ("original", "ink", "plane", "ordered")
CONTROL = ("original", "line", "inventory", "ordered")


def ledger(tag, key):
    return s.W / (tag + "-" + key + ".jsonl.gz")


def authenticate(pin):
    report = s.read("sealed", pin)
    run = seal.checked(report["write"])
    mark = ws.read("recount", s.ORIGINAL)
    earlier = ws.read("result", mark["result"])
    record, db = prior.authenticate(earlier["sealed"])
    assert mark["passed"] and record["sources"] == report["sources"] == run["sources"]
    assert record["prior"] == report["prior"] and report["cases"] == 13271
    with ExitStack() as stack:
        data = emit.stages(run["sources"], stack)
        for task in emit.STUDIES:
            base = db[task]["original"]
            found = {}
            for row in seal.walk(data[task], task, run, False):
                k = row["row"], row["view"]
                if k in found or any(
                    row[f] != base[k][f]
                    for f in ("id", "input", "images", "group", "n", "limit")
                ):
                    raise ValueError("Prompt disagreement")
                found[k] = row
            assert found.keys() == base.keys()
            db[task]["ordered"] = found
    return report, db


def controls(db):
    out = {}
    for key, rows in db.items():
        other = out[key] = {k: rows[k] for k in ("original", "line", "ordered")}
        other["inventory"] = {}
        for addr, row in rows["ordered"].items():
            gate = row["gate"]
            ref = rows["plane" if gate["plane"] else "original"][addr]
            if any(row[f] != ref[f] for f in ("packet", "record", "marks")):
                raise ValueError(
                    "Cannot attribute an archived response to this controller"
                )
            other["inventory"][addr] = rows[
                "plane" if gate["token"] > 0.5 else "original"
            ][addr]
    return out


def switches(rows):
    out = defaultdict(Counter)
    for k, z in rows["ordered"].items():
        a, b = z["gate"]["plane"], z["gate"]["token"] > 0.5
        item = out[z["task"] + "/" + z["view"]]
        item.update(
            n=1,
            ordered=int(a),
            inventory=int(b),
            difference=int(a != b),
            changed_packet=int(
                a != b and rows["plane"][k]["packet"] != rows["original"][k]["packet"]
            ),
            from_line=int(a != rows["line"][k]["gate"]["plane"]),
            tied=int(z["gate"]["line"] == 0.5),
            caps=int(z["record"]["stop"] == "cap"),
        )
    return dict(out)


def decision(main, other):
    # Keep the old nine explicit requirements and evaluate order vs inventory independently.
    a, b = (
        main["transfer"]["paired"],
        {k: v["paired"] for k, v in main["retention"].items()},
    )
    p = b["reading"]
    u = "ordered-original/photograph"
    criteria = dict(
        photo=a[u]["lower"] > 0,
        reading=p[u]["lower"] > 0,
        book=b["book"][u]["lower"] > 0,
        exchange=p["ordered/photograph-replacement"]["lower"] > 0,
        typed=a["ordered-original/typed"]["lower"] > -0.01,
        en_zh=b["wmt22/en-zh"][u]["lower"] > -0.02,
        zh_en=b["wmt22/zh-en"][u]["lower"] > -0.02,
        ink_photo=a["ordered-ink/photograph"]["lower"] > -0.01,
        ink_pair=p["ordered-ink/photograph"]["lower"] > -0.06,
    )
    v = other["retention"]
    effect = v["reading"]["paired"]["ordered-inventory/photograph"]
    z = v["book"]["metrics"]
    book = z["ordered"]["photograph"]["both"] - z["inventory"]["photograph"]["both"]
    return dict(
        conditions=criteria,
        passed=all(criteria.values()),
        exact_reuse=True,
        ordered_edge=effect["lower"] > 0 and book >= 0,
        inventory_edge=effect["upper"] < 0 and book <= 0,
    )


def main(pin):
    t = s.begin("result")
    report, db = authenticate(pin)
    before = ws.read("recount", s.ORIGINAL)
    baseline = ws.read("result", before["result"])
    bound = report["bindings"] | s.bind(
        s.path("sealed"),
        s.R / "grade.py",
        ws.R / "grade.py",
        rot.R / "grade.py",
        old.R / "tenths.py",
        old.R / "assess.py",
        vg.CODE,
    )
    second = controls(db)
    counts = {k: switches(v) for k, v in db.items()}
    with sources.Transfer(report["sources"]) as data:
        table, digests = common.table(data, db, ORDER, destination=ledger)
    prior.matches(table, baseline, ORDER[:-1])
    print("graded 13271 original replies", flush=True)
    with sources.Transfer(report["sources"]) as data:
        auxiliary, extra = common.table(data, second, CONTROL, destination=ledger)
    prior.matches(auxiliary, baseline, ("line", "original"))
    prior.matches(auxiliary, table, ("original", "ordered"))
    outcome = decision(table, auxiliary)
    print("decision", outcome, flush=True)
    opposition = prior.conflicts(
        c.consume(ledger("ink", "panel"), digests["panel"]),
        db[emit.RETENTION]["ordered"],
    )
    assert sum(x["pairs"] for x in opposition.values()) == 320
    s.publish(
        "result",
        t,
        bound,
        **table,
        controls=auxiliary,
        order=ORDER,
        control_order=CONTROL,
        sealed=pin,
        fit=report["fit"],
        prior=before["result"],
        files={"ink": digests, "line": extra},
        decision=outcome,
        switches=counts,
        opposite=opposition,
        photo_seed=old.SEED,
        retention_seed=vg.SEED,
        draws=assess.DRAWS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
