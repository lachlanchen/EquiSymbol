"""Recompute the two decisions from the full, independently read packets."""

import sys
from research.ink_prediction import recount as audit, emit, study as old
from research.visual_dialogue import common as c
from research.reading_gain import recount as prior
from . import grade, study as s


def check(record, db, order, *, source=grade.ledger):
    names = dict(zip(audit.NAMES, order, strict=True))
    remap = {
        k: {slot: readers[name] for slot, name in names.items()}
        for k, readers in db.items()
    }
    tag = order[1]

    def rows(label):
        return c.consume(source(tag, label), record["files"][tag][label])

    entries = audit.images(rows("photo"), remap[emit.SCENES])
    images = audit.test_table(entries, prior.slab(record["transfer"], order))
    n, groups = audit.legacy(rows("panel"), remap[emit.RETENTION])
    rest = audit.check_retention(
        groups,
        {k: prior.slab(values, order) for k, values in record["retention"].items()},
    )
    assert n + len(entries) * 8 == 53084 and images["photos"] == 3166
    rest["paired"] = {
        task: {names[k]: v for k, v in table.items()}
        for task, table in rest["paired"].items()
    }
    return dict(order=order, photos=images, retained=rest)


def rules(record):
    photo = record["transfer"]["paired"]
    panel = record["retention"]
    text = panel["reading"]["paired"]
    primary = [tab["plane-tile/photograph"] for tab in [photo, text]]

    def read(tab, k):
        obj = tab[k]
        assert obj["lower"] <= obj["upper"]
        return obj["lower"]

    obj = {
        "plane_over_tile": min(x["lower"] for x in primary) > 0,
        "tile_over_plane": max(x["upper"] for x in primary) < 0,
        "readers": {},
    }
    for reader in ("tile", "plane"):
        fit = s.read("fit-" + reader, record["fit"][reader])
        assert fit["trainable"] == 81920 and fit["ratio"] == 148
        category = {}
        for ref in ("gain", "original"):
            key = reader + "-" + ref + "/photograph"
            category[ref + "_passage"] = read(text, key) > 0
            category[ref + "_photo"] = read(photo, key) > 0
        category["reject_exchange"] = read(text, reader + "/photograph-replacement") > 0
        requirements = {
            "above_original": read(photo, reader + "-original/photograph") > 0,
            "maintains_type": read(photo, reader + "-original/typed") > -0.01,
            "maintains_ink": read(photo, reader + "-ink/photograph") > -0.01,
            "retains_reading": read(text, reader + "-ink/photograph") > -0.06,
            "update_size": fit["trainable"] * 100 <= 12124160,
        }
        for group in ("book", "reading", "wmt22/zh-en", "wmt22/en-zh"):
            minimum = -0.02 if group.startswith("wmt") else -0.03
            requirements[group] = (
                read(panel[group]["paired"], reader + "-original/photograph") > minimum
            )
        obj["readers"][reader] = dict(
            learning=category,
            improves=False not in category.values(),
            replacement=requirements,
            substitute=False not in requirements.values(),
        )
    if obj != record["decision"]:
        raise ArithmeticError("Rule mismatch")


def main(pin):
    t = s.begin("recount")
    record = s.read("result", pin)
    seal, db = grade.authenticate(record["sealed"])
    assert record["fit"] == seal["fit"] and len(record["transfer"]["paired"]) == 25
    details = []
    for i, order in enumerate(
        [("original", "ink", "tile", "plane"), ("original", "gain", "tile", "plane")]
    ):
        assert record["orders"][i] == list(order)
        details.append(check(record, db, order))
    rules(record)
    bindings = record["bindings"] | s.bind(
        s.path("result"),
        s.R / "recount.py",
        s.gain.R / "recount.py",
        old.R / "recount.py",
        c.R / "controls.py",
    )
    s.publish(
        "recount",
        t,
        bindings,
        result=pin,
        verification=details,
        added=26542,
        distinct=66355,
        prior_rechecked=39813,
        passed=True,
        method="Independent image credit, passage scoring and intervals. Shared renderer and text normalizer.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
