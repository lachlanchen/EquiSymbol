"""Family-level loss of precision against the selected float illustrated writer."""

from __future__ import annotations
from collections import defaultdict, Counter
import time
import sys
import cv2
import numpy as np
import torch
from radial.stream_illustrated_writer import image
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.emit_stream_illustrated import capture, location, intake, ORDER, portfolio
from research.grade_stream_entry_pairs import same_json
from research import grade_stream_illustrated as base
from research.emit_stream_compact_reference import check, readback, OUT, DIR, restore, TRIAL

RESULT = OUT / "result.json"
LOG = DIR / "grades.jsonl.gz"
SEED = 20261231


def compare(before, after, bank):
    # Preserve the byte sequence even for an unfinished text scalar.
    def split(r):
        return b"".join(bank[x] for x in r.actions if x < len(bank) and x < base.END), [
            v.digest for v in base.painted(r, bank)
        ]

    a, b = split(before), split(after)
    return dict(
        text=a[0] == b[0],
        pictures=a[1] == b[1],
        stop=before.stop == after.stop,
        actions=before.actions == after.actions,
        all=before.stop == after.stop
        and a == b
        and before.visual.fingerprint == after.visual.fingerprint,
    )


def row(agent, i, arm, tag, data, gold, score):
    current = readback(i)
    file, address = location(arm, i)
    (previous,) = load_rows(file, read(address)["outputs"])
    assert (
        all(score[k] == tag[k] for k in tag)
        and current["tag"] == previous["tag"] == tag
        and score["id"] == gold["id"]
    )
    q = intake(agent, tag, data)
    assert current["source"] == previous["source"] and same_json(capture(q), current["source"])
    target = agent.model.shelf.lookup(gold["raw"]["c"])
    pictures = [image(agent.model.shelf, y) for y in gold["items"]]
    assert [p.digest for p in pictures] == gold["targets"] and gold["family"] == target.group == score[
        "group"
    ]
    fields = dict(group=target.group, available=score["available"], language=score["language"])
    scores = {}
    replies = {}
    for label, release in (("packed", current), ("float", previous)):
        rotations = None
        for moved, name in [(False, label), (True, label + "_moved")]:
            r = release["shifted"] if moved else release["original"]
            if r is None:
                assert moved and not rotations
                scores[name] = scores[label]
                replies[name] = replies[label]
                continue
            k, doc, value = base.illustrated(agent, arm, q, r, moved)
            if not moved:
                rotations = bool(doc and len(portfolio(doc)) > 1)
                assert rotations == (release["shifted"] is not None)
            else:
                assert r["title"] == release["original"]["title"]
            points = base.earned(
                k, doc, value, target, gold["mandarin"], pictures, agent.joint.alphabet.words
            )
            if label == "float" and score["scores"][arm + ("_moved" if moved else "")] != points:
                raise ValueError("Original scores changed")
            scores[name] = points
            replies[name] = value
    assert (
        current["exported"]["streams"]["answer"]["fingerprint"] == replies["packed"].visual.fingerprint
    )
    diffs = {
        k: compare(replies["float" + k], replies["packed" + k], agent.joint.alphabet.words)
        for k in ("", "_moved")
    }
    return dict(**tag, **fields, scores=scores, same=diffs, elapsed=current["seconds"])


def summarize(cases):
    if len(cases) != 64 or len(set(r["group"] for r in cases)) != len(cases):
        raise ValueError("Missing family")
    rng = np.random.default_rng(SEED)
    draw = rng.integers(0, 64, (10_000, 64))

    def tally(arm, rows):
        return dict(
            n=len(rows), **{k: sum(bool(r["scores"][arm][k]) for r in rows) for k in base.METRICS}
        )

    def pair(k, delta):
        v = np.array(
            [int(r["scores"]["packed" + k][delta]) - int(r["scores"]["float" + k][delta]) for r in cases]
        )
        return dict(
            delta=float(v.mean()),
            gains=int(sum(v > 0)),
            losses=int(sum(v < 0)),
            interval=np.percentile(v[draw].mean(1), [2.5, 97.5]).tolist(),
        )

    def info(arm):
        return dict(
            all=tally(arm, cases),
            eligible=tally(arm, [r for r in cases if r["available"]]),
            en=tally(arm, [r for r in cases if r["language"] == "en"]),
            zh=tally(arm, [r for r in cases if r["language"] == "zh"]),
        )

    totals = {}
    for code in ("", "_moved"):
        same = Counter()
        for r in cases:
            same.update(r["same"][code])
        totals["moved" if code else "regular"] = dict(
            packed=info("packed" + code),
            original=info("float" + code),
            parity=dict(same),
            comparisons={
                k: pair(code, k) for k in ("main", "grounded", "title", "pictures", "construction")
            },
        )
    return totals


def paired(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    if len(groups) != 128 or Counter(map(len, groups.values())) != {2: 64, 3: 64}:
        raise ValueError("Overlapping or incomplete groups")
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(groups), (10000, len(groups)))

    def compute(m):
        def rates(arm):
            return np.array(
                [np.mean([int(x["scores"][arm][m]) for x in col]) for col in groups.values()]
            )

        a = rates("packed")
        b = rates("float")
        return dict(
            float=float(b.mean()),
            packed=float(a.mean()),
            difference=float((a - b).mean()),
            interval=np.percentile((a - b)[indices].mean(1), [2.5, 97.5]).tolist(),
        )

    return {m: compute(m) for m in ("main", "grounded", "title", "pictures", "construction")}


@torch.inference_mode()
def main(freeze, speed, original):
    env = cpu()
    cv2.setNumThreads(1)
    t = time.perf_counter()
    if (
        not __debug__
        or RESULT.exists()
        or LOG.exists()
        or sha(TRIAL) != speed
        or sha(base.RESULT) != original
    ):
        raise ValueError("Unexpected study record")
    current, requests = check(freeze)
    ref = read(base.RESULT)
    if read(TRIAL)["freeze"] != freeze:
        raise ValueError("Changed runtime")
    plan, _ = base.close(ref["freeze"])
    if plan != current["base"]:
        raise ValueError("Different comparison")
    old = load_rows(base.LEDGER, ref["ledger"])
    gold = base.targets(plan)
    a, w, c = restore(current)
    out = []
    try:
        for i, ((tag, data), oldrow) in enumerate(zip(requests, old, strict=True)):
            out.append(row(a, i, w.arm, tag, data, gold[tag["kind"]][tag["ordinal"]], oldrow))
            if (i + 1) % 40 == 0:
                print(i + 1, round(time.perf_counter() - t, 1))
    finally:
        a.close()
    arms = {
        k: {v: summarize([r for r in out if r["kind"] == k and r["view"] == v]) for v in views}
        for k, views in ORDER.items()
    }
    main = all(arms[k][v]["regular"]["packed"]["all"]["main"] > 32 for k in arms for v in arms[k])

    def good(z):
        return 2 * z["grounded"] > z["n"]

    cites = all(
        good(arms[k][v]["regular"]["packed"]["eligible"])
        for k in arms
        for v in arms[k]
        if v != "drawing"
    )
    contrasts = paired(out)
    protected = all(contrasts[z]["interval"][0] > -0.05 for z in ["main", "grounded"])
    parent = ref["checks"]["deployment"]
    decision = dict(
        accuracy=main,
        citation=cites,
        noninferior=protected,
        parent=parent,
        eligible=main and cites and protected and parent,
    )
    write(
        RESULT,
        dict(
            precision=freeze,
            speed=speed,
            prior=original,
            writer=plan["mode"],
            by_task=arms,
            equal_family=contrasts,
            seconds={k: sum(r["elapsed"][k] for r in out) for k in out[0]["elapsed"]},
            seed=SEED,
            code=sha(__file__),
            ledger=save_rows(LOG, out),
            gate=decision,
            cost=receipt(env, t),
        ),
    )
    print("complete", sha(RESULT), decision)


if __name__ == "__main__":
    main(*sys.argv[1:])
