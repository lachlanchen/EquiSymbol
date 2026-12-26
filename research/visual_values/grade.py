"""Compare free answers from two ways of storing information in the page."""

import sys
from research.ink_prediction import assess, sources, study as old
from research.ink_transport import study as transport
from research.reading_gain import study as gain
from research.reading_rotation import grade as scoring, study as rotation
from research.visual_dialogue import grade as vg
from . import study as s, seal

ORDER = ("original", "ink", "level", "detail")


def ledger(tag, key):
    return s.W / (tag + "-" + key + ".jsonl.gz")


def authenticate(pin):
    return scoring.authenticate(pin, study=s, packets=seal)


def decisions(table):
    photo = table["transfer"]["paired"]
    panel = table["retention"]
    pairs = panel["reading"]["paired"]

    def check(reader):
        def exceeds(rows, suffix, floor=0):
            return rows[reader + suffix]["lower"] > floor

        conditions = dict(
            photos=exceeds(photo, "-original/photograph"),
            reading=exceeds(pairs, "-original/photograph"),
            book=exceeds(panel["book"]["paired"], "-original/photograph"),
            exchange=exceeds(pairs, "/photograph-replacement"),
            typed=exceeds(photo, "-original/typed", -0.01),
            en_zh=exceeds(
                panel["wmt22/en-zh"]["paired"], "-original/photograph", -0.02
            ),
            zh_en=exceeds(
                panel["wmt22/zh-en"]["paired"], "-original/photograph", -0.02
            ),
            ink_photo=exceeds(photo, "-ink/photograph", -0.01),
            ink_pair=exceeds(pairs, "-ink/photograph", -0.06),
        )
        return dict(conditions=conditions, passed=all(conditions.values()))

    contrasts = [tab["detail-level/photograph"] for tab in (photo, pairs)]
    return dict(
        detail_over_level=all(r["lower"] > 0 for r in contrasts),
        level_over_detail=all(r["upper"] < 0 for r in contrasts),
        readers={k: check(k) for k in s.ARMS},
    )


def compare_baseline(table, prior):
    def compare(current, earlier):
        assert set(current["metrics"]) == set(ORDER)
        for k in ORDER[:2]:
            assert current["metrics"][k] == earlier["metrics"][k]
        for k, v in earlier["paired"].items():
            if set(k.split("/")[0].split("-")) <= set(ORDER[:2]):
                assert current["paired"][k] == v

    compare(table["transfer"], prior["transfer"])
    assert table["retention"].keys() == prior["retention"].keys()
    for k, value in table["retention"].items():
        compare(value, prior["retention"][k])


def main(pin, prior_pin, recount_pin):
    t = s.begin("result")
    report, db = authenticate(pin)
    prior = gain.read("result", prior_pin)
    independent = gain.read("recount", recount_pin)
    assert (
        independent["passed"]
        and independent["result"] == prior_pin
        and prior["sealed"] == report["prior"]
    )
    bind = report["bindings"] | s.bind(
        s.path("sealed"),
        s.R / "grade.py",
        rotation.R / "grade.py",
        gain.path("result"),
        gain.path("recount"),
        gain.R / "grade.py",
        transport.R / "grade.py",
        old.R / "tenths.py",
        old.R / "assess.py",
        vg.CODE,
    )
    with sources.Transfer(report["sources"]) as data:
        result, files = scoring.table(data, db, ORDER, destination=ledger)
    compare_baseline(result, prior)
    decision = decisions(result)
    print(decision, flush=True)
    s.publish(
        "result",
        t,
        bind,
        **result,
        decision=decision,
        order=ORDER,
        files={ORDER[1]: files},
        sealed=pin,
        fit=report["fit"],
        prior=prior_pin,
        recount=recount_pin,
        photo_seed=old.SEED,
        retention_seed=vg.SEED,
        draws=assess.DRAWS,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
