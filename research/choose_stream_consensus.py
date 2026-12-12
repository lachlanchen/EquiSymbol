"""Resolution agreement on the development originals and composites."""

from collections import Counter
from itertools import product
import sys
import time
import numpy as np
import cv2

from radial.stream_plate_consensus import Consensus, SIZES, MIX, VIEWS, measure, combine, needs_detail
from radial.stream_plate_scale import stage
from research.choose_stream_plate_scale import (
    PLAN as SCALE_PLAN,
    PINNED,
    PIN,
    code,
    CHOICE as BASELINE,
    config as previous,
    views,
    table,
    setup,
    ranks,
    OUT as SECOND,
    TEMP as LOCAL,
    job,
    source,
    verify,
    sha,
    write,
)

OUT = SECOND.parent / "consensus"
TEMP = LOCAL.parent / "consensus"
CHOICE = OUT / "selection.json"
CURRENT = "0f8efe788346acb4bdab61b2223afaf7b778585705f3e25e6fb705ea7cff9b0b"
PLAN = "d64663412a5e73aeb906a378589eaad9a818b55545b0d17f1eccd0178fe02b5a"
CUTS = tuple(k / 40 for k in range(4, 25))


def closure():
    return {
        **code(),
        **{
            p: sha(p)
            for p in (
                "radial/stream_plate_consensus.py",
                "research/choose_stream_consensus.py",
                "tests/test_stream_plate_consensus.py",
            )
        },
    }


def evaluate(model, info):
    variants = list(product(SIZES, MIX, CUTS))
    totals = {k: np.zeros((len(variants), 3), np.int64) for k in ("original", "dense")}
    counts = Counter()
    used = Counter()
    area = Counter()
    start = time.monotonic()
    for k, pic, truth in views(info):
        low = model.locate([pic])[0]
        if needs_detail(pic.size, low):
            used[k] += 1
            pool = measure(model.net, pic, max(SIZES))
            for view in VIEWS:
                area[view] += int(np.prod(stage(pic, abs(view))[0].size))
            group = []
            for n in SIZES:
                joined = combine(pool[:n])
                for f in MIX:
                    spots = joined.pool(f)
                    scores = np.array([s.score for s in spots])
                    group.extend(ranks(truth, spots, scores, CUTS))
            totals[k] += np.stack(group)
        else:
            totals[k] += next(ranks(truth, low, np.ones(len(low)), [0.0]))
        counts[k] += 1
        if sum(counts.values()) % 64 == 0:
            print(k, counts, used, round(time.monotonic() - start, 2), flush=True)
    assert counts == dict(original=442, dense=27)
    choices = []
    for i, (n, f, c) in enumerate(variants):
        orig, dense = (table(totals[key][i]) for key in ("original", "dense"))
        choices.append(
            dict(
                views=n,
                fraction=f,
                cut=c,
                original=orig,
                dense=dense,
                score=0.5 * (orig["f1"] + dense["f1"]),
                pixels=sum(area[view] for view in VIEWS[:n]),
            )
        )
    return choices, counts, used


def select(records, score):
    valid = [q for q in records if q["original"]["f1"] >= score - 0.01]
    if not valid:
        return None
    limit = max(r["score"] for r in valid) - 0.001
    return min(
        (r for r in valid if r["score"] >= limit), key=lambda q: (q["pixels"], -q["fraction"], -q["cut"])
    )


def config(pin):
    choice = verify(CHOICE, pin)
    previous(CURRENT)
    if (
        choice["code"] != closure()
        or sha(OUT / "plan.md") != choice["plan"]
        or choice["plan"] != PLAN
        or choice["baseline"] != CURRENT
        or choice["fit"] != PINNED
    ):
        raise ValueError("changed experiment")
    bound = verify(BASELINE, CURRENT)["choice"]["original"]["f1"]
    v = select(choice["variants"], bound)
    if not v or choice["choice"] != v:
        raise ValueError("no qualified selection")
    return Consensus(v["views"], v["fraction"], v["cut"])


def main(pin):
    start = time.monotonic()
    if pin != PLAN or sha(OUT / "plan.md") != PLAN or CHOICE.exists():
        raise ValueError("registration or repeated trial")
    previous(CURRENT)
    cmp = verify(BASELINE, CURRENT)
    if cmp["plan"] != SCALE_PLAN:
        raise ValueError("prior plan")
    cv2.setNumThreads(1)
    info = source(PIN)
    with job(0.40) as owner:
        options, counts, used = evaluate(setup(owner.device), info)
        usage = owner.usage()
    selected = select(options, cmp["choice"]["original"]["f1"])
    write(
        CHOICE,
        dict(
            code=closure(),
            plan=pin,
            fit=PINNED,
            baseline=CURRENT,
            views=counts,
            triggered=used,
            data=PIN,
            variants=options,
            choice=selected,
            gpu=usage,
            seconds=time.monotonic() - start,
        ),
    )
    print(sha(CHOICE), selected)


if __name__ == "__main__":
    main(*sys.argv[1:])
