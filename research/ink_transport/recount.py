"""Independent integer voting, interval arithmetic and decision checks.

Replay the frozen earlier recount on two named subsets of the full six-arm
trial. Construct each view independently of the forward remapping.
"""

import sys

from research.ink_prediction import recount as independent, study as old, emit
from research.visual_dialogue import common as c
from . import study as s, grade


def slab(report, names):
    rename = dict(zip(names, independent.NAMES, strict=True))
    root = {k: v for k, v in report.items() if k not in ("metrics", "paired")}
    root["metrics"] = {rename[name]: report["metrics"][name] for name in names}
    paired = {}
    for key, value in report["paired"].items():
        before, sub = key.split("/")
        keys = before.split("-")
        if not set(keys) <= set(names):
            continue
        target = "-".join(rename[k] for k in keys) + "/" + sub
        if target in paired:
            raise ValueError("Duplicate interval")
        paired[target] = value
    return dict(root, paired=paired)


def check(record, db, first, second):
    order = (first, second, "state", "odds")
    # No lookup by insertion order.
    renamed = {
        key: {slot: rows[k] for slot, k in zip(independent.NAMES, order, strict=True)}
        for key, rows in db.items()
    }

    def real(label):
        return c.consume(grade.ledger(first, label), record["files"][first][label])

    inputs = independent.images(real("photo"), renamed[emit.SCENES])
    whole = independent.test_table(inputs, slab(record["transfer"], order))
    n, groups = independent.legacy(real("panel"), renamed[emit.RETENTION])
    audited = independent.check_retention(
        groups, {k: slab(v, order) for k, v in record["retention"].items()}
    )
    assert whole["photos"] == 3166 and n + len(inputs) * 8 == 53084
    # Recover the actual role names for the public diagnostic fields too.
    names = dict(zip(independent.NAMES, order, strict=True))
    audited["paired"] = {
        k: {names[slot]: data for slot, data in group.items()}
        for k, group in audited["paired"].items()
    }
    return dict(order=order, photos=whole, retained=audited)


def check_rule(record, fit):
    if (
        len(record["transfer"]["paired"]) != 36
        or fit["original_parameters"] != 8767123696
    ):
        raise ArithmeticError("Unexpected size")
    for key in ("state", "odds"):
        checks = record["decision"][key]
        count = fit["models"][key]["parameters"]
        assert count == 118784 and fit["earlier_parameters"] == 12124160
        limits = {
            "above_original": ("transfer", "original", "photograph", 0.0),
            "maintains_ink": ("transfer", "ink", "photograph", -0.01),
            "maintains_type": ("transfer", "original", "typed", -0.01),
        }
        for task in ("reading", "book", "wmt22/en-zh", "wmt22/zh-en"):
            limits[task] = (
                task,
                "original",
                "photograph",
                -0.02 if task.startswith("wmt") else -0.03,
            )
        decisions = {"update_size": fit["earlier_parameters"] >= 100 * count}
        for label, (panel, other, view, limit) in limits.items():
            table = (
                record["transfer"]
                if panel == "transfer"
                else record["retention"][panel]
            )
            decisions[label] = (
                table["paired"][key + "-" + other + "/" + view]["lower"] > limit
            )
        if checks != {"checks": decisions, "substitute": all(decisions.values())}:
            raise ArithmeticError("Inconsistent decision")
    if (record["transfer"]["paired"]["odds-state/photograph"]["lower"] > 0) != record[
        "decision"
    ]["metric"]:
        raise ArithmeticError("Metric claim disagrees with measurements")


def main(pin):
    tick = s.begin("recount")
    report = s.read("result", pin)
    closed, db = grade.authenticate(report["sealed"])
    assert closed["fit"] == report["fit"]
    fit = s.read("fit", closed["fit"])
    details = [
        check(report, db, a, b) for a, b in (("original", "ink"), ("answer", "shuffle"))
    ]
    check_rule(report, fit)
    pins = report["bindings"] | s.bind(
        s.path("result"), s.R / "recount.py", old.R / "recount.py", c.R / "controls.py"
    )
    s.publish(
        "recount",
        tick,
        pins,
        arrangements=details,
        distinct=len(old.ARMS + s.FITS) * 13271,
        added=2 * 13271,
        prior_rechecked=53084,
        passed=True,
        result=pin,
        method="Independent answer votes, printed image hashes and paired resampling. Shared text normalizer and packet interpreter.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
