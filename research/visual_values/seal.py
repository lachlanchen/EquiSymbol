"""Require all four readers with identical input and packet coverage."""

from contextlib import ExitStack
import sys
from research.visual_dialogue import common as c
from research.ink_prediction import audit, emit, study as old
from research.ink_transport import study as medium
from research.reading_gain import seal as gs, study as sg
from research.reading_rotation import seal as rotation, study as rs
from . import write, study as s


def walk(cache, task, record, pictures):
    return rotation.walk(cache, task, record, pictures, source=write.root)


def closed(pins):
    if set(pins) != set(s.ARMS):
        raise ValueError("Need both generations")
    result = {}
    for arm in s.ARMS:
        rec = s.read("write-" + arm, pins[arm])
        if rec["arm"] != arm or rec["stamp"] != write.schedule.stamp(
            arm, rec["bindings"]
        ):
            raise ValueError("Mismatched reader")
        fit = s.read("fit-" + arm, rec["fit"])
        replay = s.read("replay-" + arm, rec["replay"])
        assert replay["fit"] == rec["fit"] and replay["passed"]
        assert fit["arm"] == arm and fit["weights"] == rec["weight"]
        c.check(s.trained(arm), rec["weight"])
        result[arm] = rec
    assert len({x["sources"] for x in result.values()}) == 1
    return result


def main(level, detail, prior):
    start = s.begin("sealed")
    pins = {"level": level, "detail": detail}
    gen = closed(pins)
    prev = sg.read("sealed", prior)
    control = gs.closed(prev["write"])
    assert (
        prev["cases"] == 13271
        and prev["sources"] == control["sources"] == gen["level"]["sources"]
    )
    bases = gs.controls(control, prev["prior"])
    assert set(bases) == {"original", "ink", "state"}
    bindings = s.bind(
        s.R / "seal.py",
        old.path("sealed"),
        medium.path("sealed"),
        sg.path("sealed"),
        sg.R / "seal.py",
        old.R / "audit.py",
        medium.R / "seal.py",
        rs.R / "seal.py",
        *(s.path("write-" + arm) for arm in s.ARMS),
    )
    for arm in s.ARMS:
        bindings |= gen[arm]["bindings"]
    summary = {arm: {} for arm in s.ARMS}
    with ExitStack() as stack:
        caches = emit.stages(prev["sources"], stack)
        for task in emit.STUDIES:
            schedule = control["reports"][task]["schedule"]
            if any(
                x["reports"][task]["schedule"] != schedule
                for x in [*bases.values(), *gen.values()]
            ):
                raise ValueError("Different question order")
            for arm, rec in gen.items():
                q = summary[arm][task] = audit.summary(
                    walk(caches[task], task, rec, True), task
                )
                print(arm, task, q["cases"], flush=True)
    assert all(
        sum(row["cases"] for row in a.values()) == 13271 for a in summary.values()
    )
    s.publish(
        "sealed",
        start,
        bindings,
        emissions=pins,
        prior=prior,
        added=26542,
        verified=summary,
        fit={k: v["fit"] for k, v in gen.items()},
        sources=prev["sources"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
