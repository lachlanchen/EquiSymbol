"""Compare one stored gain field to three previously scored readers."""

from contextlib import ExitStack
from research.ink_transport import grade as transfer, study as medium

import sys
from research.ink_prediction import (
    assess as oldscore,
    study as old,
    sources,
    emit,
    tenths,
)
from research.visual_dialogue import common as c, grade
from . import study as s, seal

ORDER = ("original", "ink", "state", "gain")
MODES = ("photograph", "typed")


def authenticate(pin):
    report = s.read("sealed", pin)
    if report["cases"] != 13271:
        raise ValueError("Incomplete generation")
    row = seal.closed(report["write"])
    assert row["fit"] == report["fit"]
    earlier, previous = transfer.authenticate(report["prior"])
    assert earlier["sources"] == report["sources"] == row["sources"]
    db = {t: {k: v[k] for k in ORDER[:-1]} for t, v in previous.items()}
    del previous
    with ExitStack() as stack:
        caches = emit.stages(report["sources"], stack)
        for task in emit.STUDIES:
            seq = seal.walk(caches[task], task, row, False)
            keys = db[task]["original"]
            added = {}
            for r in seq:
                key = r["row"], r["view"]
                if key in added or any(
                    r[f] != keys[key][f]
                    for f in ("id", "images", "input", "group", "limit", "n")
                ):
                    raise ValueError("A presentation changed")
                added[key] = r
            if keys.keys() != added.keys():
                raise ValueError("Missing presentation")
            db[task]["gain"] = added
    return report, db


def validate(table, prior):
    for name, d in table.items():
        if name == "metrics":
            if set(d) != set(ORDER):
                raise ValueError("Reader absent")
            for k in ORDER[:-1]:
                if d[k] != prior[name][k]:
                    raise ValueError("Prior outcome changed " + k)
        elif name == "paired":
            other = {
                k: v
                for k, v in prior[name].items()
                if set(k.split("/")[0].split("-")) <= set(ORDER[:-1])
            }
            if {k: v for k, v in d.items() if "gain" not in k} != other:
                raise ValueError("Changed prior comparison")
        elif prior[name] != d:
            raise ValueError("Changed cohort")


def decisions(result, ratio):
    scenes = result["transfer"]["paired"]
    group = result["retention"]
    reading = group["reading"]["paired"]
    adapt = {
        key + "_photo": scenes["gain-" + key + "/photograph"]["lower"] > 0
        for key in ("original", "state")
    }
    for key in ("original", "state"):
        adapt[key + "_passage"] = reading["gain-" + key + "/photograph"]["lower"] > 0
    adapt["reject_exchange"] = reading["gain/photograph-replacement"]["lower"] > 0
    limits = dict(
        above_original=adapt["original_photo"],
        maintains_ink=scenes["gain-ink/photograph"]["lower"] > -0.01,
        maintains_type=scenes["gain-original/typed"]["lower"] > -0.01,
        update_size=ratio >= 100,
    )
    for k in grade.MAIN[:4]:
        limit = -0.03 if k in grade.PAIRED else -0.02
        limits[k] = group[k]["paired"]["gain-original/photograph"]["lower"] > limit
    limits["retains_reading"] = reading["gain-ink/photograph"]["lower"] > -0.06
    return dict(
        learning=adapt,
        improves=all(adapt.values()),
        replacement=limits,
        substitute=all(limits.values()),
    )


def ledger(tag, key):
    return s.W / (tag + "-" + key + ".jsonl.gz")


def table(data, db, tag):
    refs = list(oldscore.photos(data.turns, db[emit.SCENES]))
    for row in refs:
        for arm, view in oldscore.KEYS:
            q = row["scores"][arm][view]
            q["primary"] = tenths.consensus(q) / 10
    if len(refs) != 5000 or not all(r["clean"] for r in refs):
        raise ValueError("Source stratum changed")
    tasks = list(oldscore.retained(db[emit.RETENTION]))
    if len(tasks) != 1165:
        raise ValueError("Missing retention questions")
    files = {
        k: c.rows(ledger(tag, k), v) for k, v in (("photo", refs), ("panel", tasks))
    }
    ret = oldscore.breadth(tasks)
    return dict(transfer=oldscore.summary(refs), retention=ret), files


def main(pin, result, recount):
    start = s.begin("result")
    report, db = authenticate(pin)
    past = medium.read("result", result)
    replay = medium.read("recount", recount)
    if (
        past["sealed"] != report["prior"]
        or replay["result"] != result
        or not replay["passed"]
    ):
        raise ValueError("Earlier reports changed")
    bindings = report["bindings"] | s.bind(
        s.path("sealed"),
        s.R / "grade.py",
        medium.path("result"),
        medium.path("recount"),
        medium.R / "grade.py",
        old.R / "tenths.py",
        old.R / "assess.py",
        grade.CODE,
    )
    with sources.Transfer(report["sources"]) as data:
        raw, files = table(data, transfer.assign(db, ORDER), ORDER[0])
    measured = transfer.scored(raw, ORDER)
    validate(measured["transfer"], past["transfer"])
    assert measured["retention"].keys() == past["retention"].keys()
    for k, v in measured["retention"].items():
        validate(v, past["retention"][k])
    fitted = s.read("fit", report["fit"])
    ruling = decisions(measured, fitted["ratio"])
    print(ruling, flush=True)
    s.publish(
        "result",
        start,
        bindings,
        **measured,
        prior_result=result,
        prior_recount=recount,
        order=ORDER,
        sealed=pin,
        fit=report["fit"],
        files={ORDER[0]: files},
        decision=ruling,
        photo_seed=old.SEED,
        retention_seed=grade.SEED,
        draws=oldscore.DRAWS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
