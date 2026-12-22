"""Select the first two questions per scene and language, then freeze returned pixels."""

from collections import defaultdict
from time import perf_counter_ns as now
from zipfile import ZipFile
import sys
import cv2
import numpy as np

from equisymbol.visual_dialogue import separate_words as joint
from research.conditional_ink import emit as observed, seal as previous
from research.bilingual_evidence import source, edition, frame
from . import study as s
from .study import c

RESULT = s.W / "answers.jsonl.gz"


def roster(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        assert row["ordinal"] == i
        groups[row["language"], row["rgb"]].append(i)
    pairs = [tuple(g[:2]) for g in groups.values() if len(g) >= 2]
    summary = {}
    for arm in ("all", "en", "zh"):
        subset = [g for (lang, _), g in groups.items() if arm in ("all", lang)]
        n = sum(len(g) >= 2 for g in subset)
        summary[arm] = dict(
            questions=sum(map(len, subset)),
            photos=len({rows[g[0]]["rgb"] for g in subset}),
            single=sum(len(g) == 1 for g in subset),
            pairs=n,
            paired_photos=len({rows[g[0]]["rgb"] for g in subset if len(g) >= 2}),
            beyond_two=sum(max(len(g) - 2, 0) for g in subset),
        )
    return pairs, summary


def acquire(rows, dense, pairs):
    wanted = {i for pair in pairs for i in pair}
    raw = {}
    for batch, path in frame.groups(observed.PATH, rows, dense, pixels=True):
        with ZipFile(path) as z:
            for turn in batch:
                i = turn["ordinal"]
                if i in wanted:
                    assert i not in raw
                    raw[i] = (turn, observed.arrays(z, i, turn["arrays"]))
    assert len(raw) == len(wanted) == 2 * len(pairs)
    return raw


def identity(t):
    return frame.record(t) | dict(
        arrays=t["arrays"],
        writer=t["answer"],
        question=t["cue"]["question"]["sha"],
        reply=t["cue"]["answer"]["sha"],
    )


def solve(rows, pair, raw, archive):
    p, q = pair
    (u, left), (v, right) = raw[p], raw[q]
    assert u["rgb"] == v["rgb"] and u["size"] == v["size"]
    for k in ("boxes", "ids", "blank"):
        assert np.array_equal(left[k], right[k])
    boxes = left["boxes"]
    a = now()
    original = observed.Original(source.photo(archive, rows[p]))
    timing = dict(photo=now() - a)
    actions = {}
    for mode in joint.MODES:
        a = now()
        x, y = joint.fields(left, right, mode)
        b = now()
        choices = joint.decide(boxes, x, y)
        d = now()
        returns = {
            k: None
            if pick is None
            else [dict(choice=j, **original.take(boxes[j])) for j in pick]
            for k, pick in choices.items()
        }
        e = now()
        if mode != "exchanged":
            assert returns["independent"] == [u["arms"][mode], v["arms"][mode]]
        timing[mode] = dict(scores=b - a, decision=d - b, render=e - d)
        actions[mode] = returns
    return dict(
        turns=[identity(u), identity(v)],
        language=rows[p]["language"],
        sites=len(boxes),
        ns=timing,
        arms=actions,
    )


def main(plan, proof, old):
    t = s.begin("emit")
    cv2.setNumThreads(1)
    c.check(s.A / "protocol.md", plan)
    c.check(s.A / "proof.json", proof)
    rows, dense, b = previous.closed(old)
    pairs, population = roster(rows)
    raw = acquire(rows, dense, pairs)
    with ZipFile(edition.original("test.zip")) as photos:
        digest = c.rows(RESULT, (solve(rows, pair, raw, photos) for pair in pairs))
    s.publish(
        "emit",
        t,
        b | s.bind(s.R / "emit.py"),
        previous=old,
        population=population,
        private=digest,
        modes=list(joint.MODES),
        test_references=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
