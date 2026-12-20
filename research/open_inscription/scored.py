"""Read the computed visibility flag when opening the fixed experiment.

Keep the original selection, outputs, joint seal, comparison and statistics.
The initial grading entry point required a property in a dataclass dictionary.
"""

import sys
import numpy as np
from equisymbol.visual_dialogue.fovea import Where
from .grade import c, d, r, stats, compare as original


def unpack(row):
    expanded = row["focus"]["expanded"]
    raw = expanded["point"]
    where = Where(**raw)
    if where.accepted != (expanded["crop"] is not None):
        raise ValueError("The original address and crop disagree")
    point = dict(raw, accepted=where.accepted)
    return dict(row, focus=dict(row["focus"], expanded=dict(expanded, point=point)))


def compare(q, row, ref):
    return original(q, unpack(row), ref)


def run(pin):
    clock = c.start()
    seal = c.read(r.SEAL, pin)
    rec = r.verify(seal["emissions"])
    src = d.verify(rec["src"])
    assert (
        rec["bindings"] == seal["bindings"]
        and rec["files"] == seal["files"]
        and rec["questions"] == seal["questions"] == len(src["cases"])
    )
    dest = d.E / "result.json"
    if dest.exists():
        raise FileExistsError(dest)
    replies = c.consume(r.DEST / r.FILES[0], rec["files"][r.FILES[0]])
    key = c.consume(d.W / "reference.jsonl.gz", src["reference"])
    rows = [compare(*x) for x in zip(src["cases"], replies, key, strict=True)]
    k = src["subjects"] // 2
    draws = np.random.Generator(np.random.PCG64(d.SEED)).integers(k, size=(10000, k))
    metrics = {}
    for view in d.VIEWS:
        group = [row for row in rows if row["view"] == view]
        metrics[view] = {
            "all": stats(group, draws),
            **{
                lang: stats([r for r in group if r["lang"] == lang], draws)
                for lang in d.PROMPTS
            },
        }
        print(view, [metrics[view]["all"]["counts"][a]["success"] for a in r.ARMS])
    old = metrics["ancient"]["all"]
    modern = metrics["modern"]["all"]
    decision = dict(
        three_quarters=old["counts"]["expanded"]["success"] * 4 >= old["questions"] * 3,
        historical=old["delta"]["print"]["ci"][0] > 0,
        retention=modern["delta"]["print"]["ci"][0] >= -0.05,
    )
    out = dict(
        freeze=pin,
        reader=c.sha(d.ROOT / "scored.py"),
        first_attempt={
            "service": "19d747d998c1427dbda784674995893d",
            "exit": 1,
            "log": "ab83cb8be5d86ed014f19a7de0294f74a45dfdbc6c217a2f3bb49d3f79ef3fcb",
            "reason": "Where.accepted is a property and was not serialized",
        },
        emissions=seal["emissions"],
        src=rec["src"],
        locator=rec["locator"],
        base=rec["base"],
        subjects=k * 2,
        metrics=metrics,
        decision=decision,
        accepted=all(decision.values()),
        grades=c.rows(d.E / "grades.jsonl.gz", rows),
        cost=c.cost(clock),
    )
    print("result", c.save(dest, out), decision, out["cost"])


if __name__ == "__main__":
    run(*sys.argv[1:])
