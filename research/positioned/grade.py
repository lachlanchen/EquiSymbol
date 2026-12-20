"""Score paired reading only after both sets of intervention outputs have closed."""

import sys
from collections import defaultdict
import numpy as np

from research.visual_dialogue import common as c, grade as prior, capture
from . import source as s, write

SEED = 1200357
CODE = s.R / "grade.py"


def authorize(pin):
    info = c.read(s.E / "freeze.json", pin)
    if set(info["arms"]) != set(write.ARMS):
        raise ValueError("Require all writers")
    c.verify(info["bindings"])
    for arm, h in info["arms"].items():
        assert info["bindings"][str(write.addresses(arm)[0])] == h
        meta, _ = write.verify(arm, h)
        assert (
            meta["streams"] == info["streams"] and meta["original"] == info["original"]
        )
    c.check(c.E / "freeze.json", info["original"])
    # This repeats the custody guard for the complete earlier arms.
    return info, prior.open_panel(info["original"])


def diff(x, y):
    z = np.array(x, dtype=np.float64) - np.array(y, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(SEED))
    values = z[rng.integers(len(z), size=(10000, len(z)))].mean(axis=1)
    return dict(
        mean=float(z.mean()),
        lower=float(np.percentile(values, 2.5)),
        upper=float(np.percentile(values, 97.5)),
        gains=int((z > 0).sum()),
        losses=int((z < 0).sum()),
        ties=int((z == 0).sum()),
    )


def summarize(entries):
    groups = defaultdict(list)
    for e in entries:
        groups[e["family"]].append(e)
    assert all(sorted(x["slot"] for x in g) == [0, 1] for g in groups.values())
    good = {}
    metrics = {}
    for v in write.VIEWS:
        val = [q[v] for q in entries]
        good[v] = [all(x[v]["exact"] for x in g) for g in groups.values()]
        metrics[v] = dict(
            both=sum(good[v]),
            exact=sum(x["exact"] for x in val),
            clean=sum(x["clean"] for x in val),
            cap=sum(x["stop"] == "cap" for x in val),
            different_from_intact=sum(
                e[v]["output"] != e["complete"]["output"] for e in entries
            ),
        )
    controls = {
        a + "-" + b: diff(good[a], good[b])
        for a, b in [("words", "complete"), ("paper", "complete"), ("words", "paper")]
    }
    return dict(
        n=len(entries),
        families=len(groups),
        layers=metrics,
        same_as_previous_full_batch=sum(
            e["complete"]["output"] == e["previous"] for e in entries
        ),
        contrasts=controls,
        passed=controls["words-paper"]["lower"] > 0
        and controls["words-complete"]["lower"] > -0.05,
    )


def run(pin):
    clock = c.start()
    info, (cases, old, truth) = authorize(pin)
    scored = {}
    allrows = []
    for arm, h in info["arms"].items():
        meta, folder = write.verify(arm, h)
        seq = write.read(meta, folder)
        lookup = {(q["id"], q["layer"]): q for q in seq}
        assert len(lookup) == 1920
        out = defaultdict(list)
        for case, reference in zip(cases, truth, strict=True):
            task = case["task"]
            if task not in prior.PAIRED:
                continue
            key = case["id"]
            row = dict(
                arm=arm,
                previous=old[arm][key, prior.PRIMARY]["visible"],
                **{
                    k: case[k]
                    for k in ("task", "id", "family", "slot", "subset", "language")
                },
            )
            for v in write.VIEWS:
                row[v] = prior.rate(
                    lookup[key, v]["record"], case, reference["answers"]
                )
            allrows.append(row)
            for group in (
                task,
                task + "/" + row["language"],
                task + "/" + row["subset"],
            ):
                out[group].append(row)
        scored[arm] = {k: summarize(rows) for k, rows in out.items()}
    assert len(allrows) == 1280
    grade = c.rows(s.W / "scores.jsonl.gz", allrows)
    assert list(c.consume(s.W / "scores.jsonl.gz", grade)) == allrows
    result = dict(
        bindings={
            **info["bindings"],
            str(s.E / "freeze.json"): pin,
            **c.pins([CODE, prior.CODE, *capture.CODE]),
        },
        freeze=pin,
        metrics=scored,
        scores=grade,
        seed=SEED,
        cost=c.cost(clock),
    )
    print("graded", c.save(s.E / "result.json", result), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
