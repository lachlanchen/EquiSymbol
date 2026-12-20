"""Shuffle whole questions, preserving the same title and local tasks per step."""

from collections import Counter
import numpy as np
from research.visual_library import learn
from research.visual_dialogue import common as c

SEED = 1200367
STRATA = {"new": 4, "sign": 2, "word": 2}


def schedule(turns, steps=learn.STEPS):
    if len(turns) != steps * learn.BATCH:
        raise ValueError("Incomplete set of requests")
    rng = np.random.Generator(np.random.PCG64(SEED))
    group = {name: [] for name in STRATA}
    for i in range(0, len(turns), 2):
        a, b = turns[i : i + 2]
        if (
            a["count"]
            or not b["count"]
            or a["planes"][0] != b["planes"][1]
            or any(a[k] != b[k] for k in ("rank", "j", "pool"))
        ):
            raise ValueError("Inconsistent photographed question")
        group[a["pool"]].append(i)
    for k, v in STRATA.items():
        if len(group[k]) != steps * v:
            raise ValueError("Unexpected question frequencies")
        rng.shuffle(group[k])
    plan = []
    paired = []
    for t in range(steps):
        selected = [i for k, v in STRATA.items() for i in group[k][t * v : t * v + v]]
        paired.append(selected)
        plan.append(
            [
                *learn.batches(selected, turns),
                *learn.batches([i + 1 for i in selected], turns),
            ]
        )
    assert sorted(i for s in plan for g in s for i in g) == list(range(len(turns)))
    return plan, dict(
        **learn.summary(turns, plan),
        assignments=c.digest(c.orjson.dumps(paired)),
        prior=Counter(r["pool"] for r in turns if r["count"]),
        photographed=c.digest(
            c.orjson.dumps(
                [
                    [r["rank"], r["j"], r["planes"][0]["rgb"], r["y"]]
                    for r in turns
                    if not r["count"]
                ]
            )
        ),
    )
