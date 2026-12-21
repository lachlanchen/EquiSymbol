"""Recover the operands at the first failed check without modifying the audit.

Read only the second fixed block where the audit stopped. No results from
this trace are used to select an adapter or a validation question.
"""

import math
import sys
from . import rivals as z
from research.visual_dialogue import common as c


def diagnose(plan, *pins):
    stage = "roundoff"
    start = z.s.begin(stage, cuda=True)
    bound = z.s.bind(z.s.R / "roundoff.py", z.s.R / "rivals.py", z.s.A / "geometry.md")
    picks = z.chosen()
    z.chosen = lambda: [picks[1]]
    try:
        # With 1 block the assertions in main forbid any complete publication.
        if not __debug__:
            raise RuntimeError("Use assertions")
        z.main(plan, *pins)
        raise RuntimeError("Unexpected completed audit")
    except ArithmeticError as exc:
        if str(exc) != "Invalid probability certificate":
            raise
        frames = {}
        tb = exc.__traceback__
        while tb:
            frames[tb.tb_frame.f_code.co_name] = tb.tb_frame.f_locals
            tb = tb.tb_next
        data = frames["tests"]
        i = int(data["errors"].nonzero()[0].item())
        record = {
            k: data[k][i].tolist()
            for k in (
                "cost",
                "charge",
                "count",
                "weak",
                "binary",
                "aggregate",
                "one",
                "last",
                "mode",
                "majority",
                "t",
                "z",
            )
        }
        target = data["y"][i]
        row = data["r"][i].clone()
        row[target] = 0.0
        rest = math.fsum(row.tolist())
        record.update(
            off_target=rest,
            largest_non_target=float(row.max()),
            stable=record["count"]
            * (1 - math.sqrt(0.5 + math.sqrt(record["t"] * rest))),
        )
        context = dict(
            block=picks[1],
            step=frames["run"]["t"],
            group=frames["run"]["j"],
            site=frames["test"]["i"] + i,
            arm=frames["run"]["arm"],
        )
        c.check(z.s.A / "geometry.md", plan)
        for a, pin in zip(z.s.TRAINED, pins, strict=True):
            bound[str(z.s.path("fit-" + a))] = pin
        print(context, record, flush=True)
        z.s.publish(stage, start, bound, site=context, operands=record)


if __name__ == "__main__":
    diagnose(*sys.argv[1:])
