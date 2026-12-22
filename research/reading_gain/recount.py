"""Verify the four-way table by independently interpreting the archived actions.
The field order is fixed separately here. The compositor and text normalizer
are common to both measurements.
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


def check(record, db):
    order = ("original", "ink", "state", "gain")
    first = order[0]
    assert list(order) == record["order"]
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
        len(record["transfer"]["paired"]) != 16
        or fit["trainable"] != 81920
        or fit["ratio"] != 148
    ):
        raise ArithmeticError("Unexpected count")
    table = record["transfer"]["paired"]
    panels = record["retention"]

    def lower(data, key):
        pair = data[key]
        assert pair["lower"] <= pair["upper"]
        return pair["lower"]

    reading = panels["reading"]["paired"]
    adapts = {
        "original_photo": lower(table, "gain-original/photograph") > 0,
        "original_passage": lower(reading, "gain-original/photograph") > 0,
        "state_photo": lower(table, "gain-state/photograph") > 0,
        "state_passage": lower(reading, "gain-state/photograph") > 0,
        "reject_exchange": lower(reading, "gain/photograph-replacement") > 0,
    }
    tests = {
        "above_original": adapts["original_photo"],
        "maintains_ink": lower(table, "gain-ink/photograph") > -0.01,
        "maintains_type": lower(table, "gain-original/typed") > -0.01,
        "update_size": 12124160 >= 100 * fit["trainable"],
        "retains_reading": lower(reading, "gain-ink/photograph") > -0.06,
    }
    for k in ("reading", "book", "wmt22/en-zh", "wmt22/zh-en"):
        tests[k] = lower(panels[k]["paired"], "gain-original/photograph") > (
            -0.02 if k.startswith("wmt") else -0.03
        )
    verdict = dict(
        learning=adapts,
        improves=False not in adapts.values(),
        replacement=tests,
        substitute=False not in tests.values(),
    )
    if record["decision"] != verdict:
        raise ArithmeticError("Decision inconsistent with intervals")


def main(pin):
    tick = s.begin("recount")
    report = s.read("result", pin)
    closed, db = grade.authenticate(report["sealed"])
    assert closed["fit"] == report["fit"]
    details = check(report, db)
    check_rule(report, s.read("fit", report["fit"]))
    source = report["bindings"] | s.bind(
        s.path("result"), s.R / "recount.py", old.R / "recount.py", c.R / "controls.py"
    )
    s.publish(
        "recount",
        tick,
        source,
        **details,
        distinct=53084,
        added=13271,
        prior_rechecked=39813,
        passed=True,
        result=pin,
        method="Independent scoring of all four histories with shared text normalizer and glyph interpreter.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
