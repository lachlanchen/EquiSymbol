"""Recompute all scores and every primary and retention decision."""

import sys
from research.reading_rotation import recount as audit, study as rotation
from research.ink_prediction import study as old
from research.visual_dialogue import common as c
from . import grade, study as s


def rules(record):
    photo = record["transfer"]["paired"]
    panel = {k: v["paired"] for k, v in record["retention"].items()}
    text = panel["reading"]
    contrasts = [tab["detail-level/photograph"] for tab in [photo, text]]
    obj = {
        "detail_over_level": min(r["lower"] for r in contrasts) > 0,
        "level_over_detail": max(r["upper"] for r in contrasts) < 0,
        "readers": {},
    }
    for reader in ("level", "detail"):
        key = reader + "-original/photograph"
        alt = reader + "-ink/photograph"
        cond = {
            "photos": photo[key]["lower"] > 0,
            "typed": photo[reader + "-original/typed"]["lower"] > -0.01,
            "exchange": text[reader + "/photograph-replacement"]["lower"] > 0,
            "ink_photo": photo[alt]["lower"] > -0.01,
            "ink_pair": text[alt]["lower"] > -0.06,
        }
        for group in ("book", "reading", "wmt22/en-zh", "wmt22/zh-en"):
            name = group.split("/")[-1].replace("-", "_")
            cond[name] = panel[group][key]["lower"] > (-0.02 if "/" in group else 0)
        obj["readers"][reader] = {
            "conditions": cond,
            "passed": False not in cond.values(),
        }
    if obj != record["decision"]:
        raise ArithmeticError("Rule mismatch")


def main(pin):
    t = s.begin("recount")
    report = s.read("result", pin)
    seal, db = grade.authenticate(report["sealed"])
    order = ("original", "ink", "level", "detail")
    assert report["fit"] == seal["fit"] and report["order"] == list(order)
    assert len(report["transfer"]["paired"]) == 16
    for arm in order[2:]:
        fit = s.read("fit-" + arm, seal["fit"][arm])
        assert (
            fit["trainable"] == 6553600
            and fit["frozen"] == s.read("fit-level", seal["fit"]["level"])["frozen"]
        )
    info = audit.check(report, db, order, source=grade.ledger)
    rules(report)
    bindings = report["bindings"] | s.bind(
        s.path("result"),
        s.R / "recount.py",
        rotation.R / "recount.py",
        s.gain.R / "recount.py",
        old.R / "recount.py",
        c.R / "controls.py",
    )
    s.publish(
        "recount",
        t,
        bindings,
        result=pin,
        verification=info,
        added=26542,
        distinct=53084,
        controls=26542,
        passed=True,
        method="Separate credit, passage and bootstrap implementations. Shared renderer and normalizer.",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
