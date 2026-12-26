"""Paired question accuracy, held articles and interactions with training."""

from itertools import product
import sys

import numpy as np

from research.visual_dialogue import common as c
from research.twin_print import draw, grade as twin
from . import study as s, seal, project


VIEWS = ("raw", "flow")
SEED = 1200795
TYPES = (*draw.LAYOUTS, "both", "article")
LEDGER = s.W / "flags.jsonl.gz"


def assess(rows, targets):
    for i, (src, ans) in enumerate(targets):
        assert i == src["ordinal"]
        for j, face in product(range(2), draw.LAYOUTS):
            page = draw.page(src["passage"], src["examples"][j]["question"], face)
            spaced, _ = project.moved(page)
            for layout, image in zip(VIEWS, (page, spaced), strict=True):
                digest = twin.draw_hash(image)
                for arm in s.ARMS:
                    r = rows[arm, layout, 4 * i + 2 * j + draw.LAYOUTS.index(face)]
                    assert r["case"] == src["id"] and r["source"] == digest
                    assert 1 <= r["steps"] <= 128 and (
                        r["stop"] in c.STOP or r["steps"] == 128
                    )
                    done = r["stop"] in c.STOP
                    valid = done and r["clear"] and r["size"] <= 128
                    reply = twin.pilot.normalized(r["answer"] or "")
                    yield dict(
                        arm=arm,
                        article=i,
                        q=j,
                        face=face,
                        view=layout,
                        stop=done,
                        clear=r["clear"],
                        eligible=valid,
                        limit=r["size"] > 128,
                        steps=r["steps"],
                        ink=r["visible"],
                        packet=r["packet"],
                        exact=valid and reply == twin.pilot.normalized(ans[j]),
                        companion=valid and reply == twin.pilot.normalized(ans[1 - j]),
                    )


def report(flags, n):
    cells = {(r["arm"], r["view"], r["article"], r["q"], r["face"]): r for r in flags}
    assert len(cells) == len(flags) == n * 32
    scores = {}
    deltas = {}
    changes = {}
    for arm in s.ARMS:
        counts = scores[arm] = {}
        for view in VIEWS:
            record = counts[view] = {}
            exact = {}
            for face in draw.LAYOUTS:
                rows = [
                    cells[arm, view, i, j, face] for i, j in product(range(n), range(2))
                ]
                record[face] = {
                    k: int(sum(r[k] for r in rows))
                    for k in (
                        "stop",
                        "clear",
                        "eligible",
                        "limit",
                        "steps",
                        "exact",
                        "companion",
                    )
                }
                exact[face] = np.array(
                    [r["exact"] for r in rows], dtype=np.int8
                ).reshape(n, 2)
                record[face]["paired"] = int(exact[face].all(1).sum())
            x, y = exact.values()
            both = x * y
            record.update(both=int(both.sum()), article=int(both.all(1).sum()))
            deltas[arm, view] = {
                draw.LAYOUTS[0]: x,
                draw.LAYOUTS[1]: y,
                "both": both,
                "article": both.min(1, keepdims=True),
            }
        changes[arm] = {}
        for face in draw.LAYOUTS:
            turns = [
                [cells[arm, v, i, j, face] for v in VIEWS]
                for i, j in product(range(n), range(2))
            ]
            changes[arm][face] = {
                k: sum(a[k] != b[k] for a, b in turns)
                for k in ("packet", "ink", "stop")
            }
    ix = np.random.Generator(np.random.PCG64(SEED)).integers(0, n, size=(10000, n))

    def diff(d):
        mean = d.mean(axis=1)
        lower, u = np.quantile(mean[ix].mean(1), [0.025, 0.975])
        return dict(delta=float(mean.mean()), lower=float(lower), upper=float(u))

    contrasts = {}
    for arm in s.ARMS:
        contrasts[arm] = {}
        for key in TYPES:
            v = deltas[arm, "flow"][key] - deltas[arm, "raw"][key]
            ref = deltas["original", "flow"][key] - deltas["original", "raw"][key]
            contrasts[arm][key] = dict(
                **diff(v),
                gain=int((v > 0).sum()),
                loss=int((v < 0).sum()),
                interaction=diff(v - ref),
            )
    return dict(
        scores=scores,
        movement=changes,
        contrasts=contrasts,
        replicated=contrasts["original"]["fixed_cells"]["lower"] > 0,
    )


def main(pin, audit):
    t = s.begin("result")
    closed, rows = seal.restore(pin)
    check = s.base.read("recount", audit)
    assert (
        check["passed"]
        and s.base.read("result", check["result"])["sealed"] == closed["twin"]
    )
    _, _, targets, *_ = twin.inputs(closed["twin"])
    flags = list(assess({(r["arm"], r["version"], r["row"]): r for r in rows}, targets))
    result = report(flags, len(targets))
    b = closed["bindings"] | s.bind(
        s.path("sealed"),
        s.R / "grade.py",
        s.base.path("recount"),
        s.base.path("result"),
        s.base.R / "grade.py",
        "research/printed_language/grade.py",
    )
    s.publish(
        "result",
        t,
        b,
        sealed=pin,
        twin_recount=audit,
        articles=len(targets),
        replies=len(flags),
        ledger=c.rows(LEDGER, flags),
        seed=SEED,
        draws=10000,
        **result,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
