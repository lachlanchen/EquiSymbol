"""Two overlapping four-reader tables, identical heads, histories and draws."""

from contextlib import ExitStack
import sys
from research.ink_prediction import (
    assess as scorer,
    emit,
    sources,
    study as old,
    tenths,
)
from research.ink_transport import grade as remapping, study as transport
from research.reading_gain import grade as gs, study as gain
from research.visual_dialogue import common as c, grade as vg
from . import study as s, seal

ORDERS = (("original", "ink", "tile", "plane"), ("original", "gain", "tile", "plane"))


def authenticate(pin, *, study=s, packets=seal):
    report = study.read("sealed", pin)
    assert report["added"] == 26542
    emissions = packets.closed(report["emissions"])
    earlier, db = gs.authenticate(report["prior"])
    assert earlier["sources"] == report["sources"] and report["fit"] == {
        arm: t["fit"] for arm, t in emissions.items()
    }
    with ExitStack() as stack:
        inputs = emit.stages(report["sources"], stack)
        for task in emit.STUDIES:
            del db[task]["state"]
            base = db[task]["original"]
            for arm, rec in emissions.items():
                found = {}
                for row in packets.walk(inputs[task], task, rec, False):
                    key = row["row"], row["view"]
                    if key in found or any(
                        base[key][f] != row[f]
                        for f in ("id", "input", "images", "group", "n", "limit")
                    ):
                        raise ValueError("Unexpected request")
                    found[key] = row
                assert base.keys() == found.keys()
                db[task][arm] = found
    return report, db


def ledger(tag, key):
    return s.W / (tag + "-" + key + ".jsonl.gz")


def table(inputs, db, order, *, destination=ledger):
    mapped = remapping.assign(db, order)
    scene = list(scorer.photos(inputs.turns, mapped[emit.SCENES]))
    assert len(scene) == 5000 and all(q["clean"] for q in scene)
    for entry in scene:
        for k, v in scorer.KEYS:
            row = entry["scores"][k][v]
            row["primary"] = tenths.consensus(row) / 10
    panel = list(scorer.retained(mapped[emit.RETENTION]))
    assert len(panel) == 1165
    files = {
        k: c.rows(destination(order[1], k), rows)
        for k, rows in (("photo", scene), ("panel", panel))
    }
    return remapping.scored(
        dict(transfer=scorer.summary(scene), retention=scorer.breadth(panel)), order
    ), files


def combine(tables, earlier):
    expected = {"original", "ink", "gain", "tile", "plane"}

    def one(records, previous):
        answer = {"metrics": {}, "paired": {}}
        for rec in records:
            for k, v in rec.items():
                if k in ("metrics", "paired"):
                    for key, datum in v.items():
                        if answer[k].setdefault(key, datum) != datum:
                            raise ValueError("Non-reproducible duplicate cells")
                else:
                    assert answer.setdefault(k, v) == v
        assert set(answer["metrics"]) == expected
        for key, metrics in previous["metrics"].items():
            if key in expected:
                assert answer["metrics"][key] == metrics
        for key, metrics in previous["paired"].items():
            if set(key.split("/")[0].split("-")) <= expected:
                assert answer["paired"].setdefault(key, metrics) == metrics
        return answer

    keys = earlier["retention"].keys()
    assert all(t["retention"].keys() == keys for t in tables)
    photo = one([t["transfer"] for t in tables], earlier["transfer"])
    assert len(photo["paired"]) == 25
    return dict(
        transfer=photo,
        retention={
            k: one([t["retention"][k] for t in tables], earlier["retention"][k])
            for k in keys
        },
    )


def decisions(result, fits):
    scenes = result["transfer"]["paired"]
    tests = result["retention"]
    reading = tests["reading"]["paired"]

    def one(arm):
        adapt = {}
        for k in ("original", "gain"):
            adapt[k + "_photo"] = scenes[arm + "-" + k + "/photograph"]["lower"] > 0
            adapt[k + "_passage"] = reading[arm + "-" + k + "/photograph"]["lower"] > 0
        adapt["reject_exchange"] = reading[arm + "/photograph-replacement"]["lower"] > 0
        subs = dict(
            above_original=adapt["original_photo"],
            maintains_ink=scenes[arm + "-ink/photograph"]["lower"] > -0.01,
            maintains_type=scenes[arm + "-original/typed"]["lower"] > -0.01,
            update_size=fits[arm]["ratio"] >= 100,
            retains_reading=reading[arm + "-ink/photograph"]["lower"] > -0.06,
        )
        for k in vg.MAIN[:4]:
            limit = -0.03 if k in vg.PAIRED else -0.02
            subs[k] = tests[k]["paired"][arm + "-original/photograph"]["lower"] > limit
        return dict(
            learning=adapt,
            improves=all(adapt.values()),
            replacement=subs,
            substitute=all(subs.values()),
        )

    primary = [t["plane-tile/photograph"] for t in [scenes, reading]]
    return dict(
        plane_over_tile=all(p["lower"] > 0 for p in primary),
        tile_over_plane=all(p["upper"] < 0 for p in primary),
        readers={arm: one(arm) for arm in s.ARMS},
    )


def main(pin, prior_pin, recount_pin):
    t = s.begin("result")
    report, db = authenticate(pin)
    prior = gain.read("result", prior_pin)
    independent = gain.read("recount", recount_pin)
    assert (
        independent["passed"]
        and prior_pin == independent["result"]
        and prior["sealed"] == report["prior"]
    )
    bind = report["bindings"] | s.bind(
        s.path("sealed"),
        s.R / "grade.py",
        gain.path("result"),
        gain.path("recount"),
        gain.R / "grade.py",
        transport.R / "grade.py",
        old.R / "tenths.py",
        old.R / "assess.py",
        vg.CODE,
    )
    files = {}
    out = []
    for order in ORDERS:
        with sources.Transfer(report["sources"]) as data:
            tab, ledger_files = table(data, db, order)
        out.append(tab)
        files[order[1]] = ledger_files
        print("scored", order, flush=True)
    result = combine(out, prior)
    fits = {k: s.read("fit-" + k, v) for k, v in report["fit"].items()}
    decision = decisions(result, fits)
    print(decision, flush=True)
    s.publish(
        "result",
        t,
        bind,
        **result,
        decision=decision,
        orders=ORDERS,
        files=files,
        sealed=pin,
        fit=report["fit"],
        prior=prior_pin,
        recount=recount_pin,
        photo_seed=old.SEED,
        retention_seed=vg.SEED,
        draws=scorer.DRAWS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
