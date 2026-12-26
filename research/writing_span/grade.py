"""Real responses first. Keep the two archive-based interventions separate."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import sys
from research.ink_prediction import emit, study as old, sources, assess
from research.visual_dialogue import common as c, grade as vg
from research.reading_rotation import grade as common, study as rot
from research.ink_transport import study as transport
from . import study as s, seal

ORDER = ("original", "ink", "plane", "line")
CONTROL = ("original", "print", "token", "line")


def ledger(tag, key):
    return s.W / (tag + "-" + key + ".jsonl.gz")


def authenticate(pin):
    report = s.read("sealed", pin)
    run = seal.checked(report["write"])
    earlier, db = common.authenticate(report["prior"])
    assert (
        earlier["sources"] == report["sources"] == run["sources"]
        and report["cases"] == 13271
    )
    with ExitStack() as stack:
        data = emit.stages(run["sources"], stack)
        for task in emit.STUDIES:
            root = db[task]
            for k in list(root):
                if k not in ORDER:
                    del root[k]
            found = {}
            for r in seal.walk(data[task], task, run, False):
                key = r["row"], r["view"]
                reference = root["original"][key]
                if key in found or any(
                    r[f] != reference[f]
                    for f in ("id", "input", "images", "group", "n", "limit")
                ):
                    raise ValueError("New prompt mismatched")
                found[key] = r
            assert found.keys() == root["original"].keys()
            root["line"] = found
    return report, db


def repeat_branch(rows):
    stats = defaultdict(Counter)
    for address, row in rows["line"].items():
        name = "plane" if row["gate"]["plane"] else "original"
        ref = rows[name][address]
        count = stats[row["task"] + "/" + row["view"]]
        count["cases"] += 1
        count["plane"] += int(row["gate"]["plane"])
        count["token_plane"] += int(row["gate"]["token"] > 0.5)
        count["different"] += int((row["gate"]["token"] > 0.5) != row["gate"]["plane"])
        count["tied"] += int(row["gate"]["line"] == 0.5)
        count["near"] += int(abs(row["gate"]["line"] - 0.5) <= 0.01)
        count["packet_delta"] += int(row["packet"] != ref["packet"])
        count["action_delta"] += int(row["marks"] != ref["marks"])
        count["different_record"] += int(row["record"] != ref["record"])
        count["caps"] += int(row["record"]["stop"] == "cap")
    return dict(stats)


def controls(db):
    result = {}
    for label, rows in db.items():
        ref = result[label] = {k: rows[k] for k in ("original", "line")}
        for k in ("token", "print"):
            ref[k] = {}
            for key, a in rows["line"].items():
                use = a["gate"]["token"] > 0.5 if k == "token" else a["view"] != "typed"
                ref[k][key] = rows["plane" if use else "original"][key]
    return result


def conflicts(rows, records, *, names=old.ARMS):
    groups = defaultdict(list)
    for i, v in enumerate(rows):
        if v["task"] not in ("book", "reading"):
            continue
        t = v["scores"]
        plain, _, turn, learned = [t[k]["photograph"]["exact"] for k in names]
        forecast = records[i, "photograph"]["gate"]["line"]
        groups[(v["task"], v["family"])].append(
            (bool(plain), bool(turn), bool(learned), forecast)
        )
    out = defaultdict(Counter)
    for (task, _), pair in groups.items():
        assert len(pair) == 2
        a = out[task]
        a["pairs"] += 1
        a["solved"] += int(all(p[2] for p in pair))
        a["static"] += int(any(all(p[i] for p in pair) for i in [0, 1]))
        if all(p[0] or p[1] for p in pair):
            a["reachable"] += 1
            lo = [x for u, v, _, x in pair if not v]
            hi = [x for u, v, _, x in pair if not u]
            works = not lo or not hi or max(lo) < min(hi)
            a["one_threshold"] += int(works)
            a["opposed"] += int(bool(lo and hi))
            a["order_conflict"] += int(not works)
            a["opposed_solved"] += int(bool(lo and hi) and all(p[2] for p in pair))
    return dict(out)


def decision(table, control, exact):
    a, b = table["transfer"]["paired"], table["retention"]
    p = b["reading"]["paired"]
    photo = "-original/photograph"
    criteria = dict(
        photo=a["line" + photo]["lower"] > 0,
        reading=p["line" + photo]["lower"] > 0,
        book=b["book"]["paired"]["line" + photo]["lower"] > 0,
        exchange=p["line/photograph-replacement"]["lower"] > 0,
        typed=a["line-original/typed"]["lower"] > -0.01,
        en_zh=b["wmt22/en-zh"]["paired"]["line" + photo]["lower"] > -0.02,
        zh_en=b["wmt22/zh-en"]["paired"]["line" + photo]["lower"] > -0.02,
        ink_photo=a["line-ink/photograph"]["lower"] > -0.01,
        ink_pair=p["line-ink/photograph"]["lower"] > -0.06,
    )
    contrasts = [
        x["paired"]["line-token/photograph"]
        for x in (control["transfer"], control["retention"]["reading"])
    ]
    return dict(
        conditions=criteria,
        passed=all(criteria.values()),
        exact_reuse=exact,
        physical_edge=exact and all(x["lower"] > 0 for x in contrasts),
        token_edge=exact and all(x["upper"] < 0 for x in contrasts),
    )


def matches(tab, other, names):
    for k in names:
        assert tab["transfer"]["metrics"][k] == other["transfer"]["metrics"][k]
        for a, b in tab["retention"].items():
            assert b["metrics"][k] == other["retention"][a]["metrics"][k]


def main(pin, result, recount):
    t = s.begin("result")
    report, db = authenticate(pin)
    prior = rot.read("result", result)
    audit = rot.read("recount", recount)
    assert (
        audit["passed"]
        and audit["result"] == result
        and prior["sealed"] == report["prior"]
    )
    bind = report["bindings"] | s.bind(
        s.path("sealed"),
        s.R / "grade.py",
        rot.path("recount"),
        rot.path("result"),
        rot.R / "grade.py",
        transport.R / "grade.py",
        old.R / "tenths.py",
        old.R / "assess.py",
        vg.CODE,
    )
    repeats = {k: repeat_branch(v) for k, v in db.items()}
    exact = all(
        sum(q[k] for k in ("packet_delta", "action_delta", "different_record")) == 0
        for counts in repeats.values()
        for q in counts.values()
    )
    with sources.Transfer(report["sources"]) as data:
        table, digests = common.table(data, db, ORDER, destination=ledger)
    matches(table, prior, ORDER[:-1])
    print("primary responses graded", flush=True)
    with sources.Transfer(report["sources"]) as data:
        descriptive, extra = common.table(
            data, controls(db), CONTROL, destination=ledger
        )
    matches(table, descriptive, ("original", "line"))
    outcomes = decision(table, descriptive, exact)
    print("intersections", outcomes, flush=True)
    opposition = conflicts(
        c.consume(ledger("ink", "panel"), digests["panel"]), db[emit.RETENTION]["line"]
    )
    assert sum(x["pairs"] for x in opposition.values()) == 320
    s.publish(
        "result",
        t,
        bind,
        **table,
        controls=descriptive,
        order=ORDER,
        control_order=CONTROL,
        sealed=pin,
        fit=report["fit"],
        prior=result,
        prior_recount=recount,
        files={"ink": digests, "print": extra},
        agreement=repeats,
        decision=outcomes,
        opposite=opposition,
        photo_seed=old.SEED,
        retention_seed=vg.SEED,
        draws=assess.DRAWS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
