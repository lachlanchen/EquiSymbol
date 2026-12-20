"""Screen the observed first action for dependence on both page orders.

This is a conditional diagnostic, never the source of a model answer.
"""

from collections import Counter, defaultdict
from fractions import Fraction
import math
import sys

import numpy as np
from . import free, readout, closure, scoring, messages, project
from .download import c, E, W, R


def coefficients(values):
    """Return a, b, c and d (center, image, request and interaction)."""
    p, q, r, s = (Fraction(x) for x in values)
    return (
        (p + q + r + s) / 4,
        (p + q - r - s) / 4,
        (p - q + r - s) / 4,
        (p - q - r + s) / 4,
    )


def signs(first, second):
    values = [
        Fraction(float(a)) - Fraction(float(b))
        for a, b in zip(first, second, strict=True)
    ]
    x, y, z, w = values
    center, image, request, cross = coefficients(values)
    margins = (x, -y, -z, w)
    strict = all(x > 0 for x in margins)
    sufficient = cross > abs(center) + abs(image) + abs(request)
    assert min(margins) <= cross
    assert (not strict or cross > 0) and (not sufficient or strict)
    assert center + cross == (x + w) / 2 and center - cross == (y + z) / 2
    return dict(
        interaction=float(cross),
        center=float(center),
        pictures=float(image),
        wording=float(request),
        minimum=float(min(margins)),
        positive=cross > 0,
        strict=strict,
        sufficient=sufficient,
        ties=sum(i == 0 for i in margins),
        wrong=sum(i < 0 for i in margins),
        right=sum(i > 0 for i in margins),
    )


def initial(case, targets, alphabet):
    pair = []
    for x in case["pages"]:
        alternatives = targets[x["id"]]
        if len(alternatives) != 1:
            return None, "ambiguous_or_absent"
        k = alternatives[0].strip()
        if len(messages.lines(k)) != 1:
            return None, "not_one_line"
        pair.append(k)
    if messages.normalize(pair[0]) == messages.normalize(pair[1]):
        return None, "same_answer"
    keys = [alphabet.encode("\n".join(p))[0] for p in (pair, pair[::-1])]
    return (keys, "eligible") if keys[0] != keys[1] else (None, "same_action")


def metrics(scores, ids, winners, whole):
    # Compare legal content and the two stop paths only, as in the deployed pen.
    a, b = ids
    main = (a, b, b, a)
    result = signs([x[a] for x in scores], [x[b] for x in scores])
    chosen = [int(i == t) for i, t in zip(winners, main, strict=True)]
    strict = []
    for s, i in zip(scores, main, strict=True):
        if i < 0 or i >= readout.surface.CONTENT:
            raise ValueError("Not content")
        valid = np.concatenate(
            (s[: readout.surface.CONTENT], s[list(readout.surface.STOPS)])
        )
        strict.append(s[i] == np.max(valid) and int((valid == s[i]).sum()) == 1)
    # Exact averaging in the two complementary views. Count only strict
    # winners, so no arbitrary ordering of equal scores enters this bound.
    pool = []
    for idx, j, partner in ((a, 0, 3), (b, 1, 2)):
        h = scores[j].astype(np.float64) + scores[partner]
        valid = np.concatenate(
            (h[: readout.surface.CONTENT], h[list(readout.surface.STOPS)])
        )
        pool.append(h[idx] == np.max(valid) and int((valid == h[idx]).sum()) == 1)
    assert not all(strict) or (all(chosen) and result["strict"] and all(pool))
    return dict(
        **result,
        first=sum(chosen),
        first_four=all(chosen),
        unique_first=all(strict),
        pooled=all(pool),
        complete=whole,
        changed_spelling=whole and not all(chosen),
        other_wins=result["strict"] and not all(chosen),
        lost_later=all(chosen) and not whole,
    )


def summarize(rows):
    numeric = ("interaction", "center", "pictures", "wording", "minimum")
    return dict(
        n=len(rows),
        means={k: math.fsum(r[k] for r in rows) / len(rows) for k in numeric},
        **{k: sum(r[k] for r in rows) for k in rows[0] if k not in numeric},
    )


def analyze(meta, graded, cases, targets):
    # Each arm was stored in actual batch order.
    alphabet = project.Alphabet.qwen(project.lexicon().alphabet.spelling)
    eligible = defaultdict(Counter)
    index = {}
    for x in cases:
        if x["section"] != "pair":
            continue
        keys, reason = initial(x, targets, alphabet)
        eligible[x["task"]][reason] += 1
        if keys is not None:
            index[x["index"]] = keys
    stats = defaultdict(dict)
    private = []
    for arm in free.ARMS:
        _, home, _ = closure.read(free.TEST, arm, meta["releases"][free.TEST][arm])
        out = {
            r["id"]: (i, r["record"]["feedback"][0])
            for i, r in enumerate(closure.records(meta, free.TEST, arm))
        }
        assert len(out) == meta["replay"][free.TEST][arm]["calls"]
        selection = defaultdict(list)
        with (home / readout.NAME).open("rb") as f:
            for i, keys in index.items():
                request = cases[i]
                seen = graded[i]
                assert seen["index"] == request["index"] == i
                imgs, wins = [], []
                for x, v in messages.DIRECTIONS:
                    j, winner = out[f"{i}/{x}{v}"]
                    f.seek(readout.BYTES * j)
                    imgs.append(readout.restore(f))
                    wins.append(winner)
                data = metrics(imgs, keys, wins, seen["counts"][arm]["all_correct"])
                selection[request["task"]].append(data)
                private.append(dict(arm=arm, index=i, **data))
        for name, tests in selection.items():
            assert len(tests) == eligible[name]["eligible"]
            stats[name][arm] = summarize(tests)
    return eligible, stats, private


def run(pin, grade):
    tick = c.start()
    dest = E / "margins.json"
    if dest.exists():
        raise FileExistsError(dest)
    meta = closure.closed(pin)
    old = c.read(E / "result.json", grade)
    assert old["freeze"] == pin
    c.verify(old["bindings"])
    cases, _ = scoring.sources.inputs(old["sources"], "held")
    graded = list(c.consume(W / "rows.jsonl.gz", old["receipts"]["rows"]))
    assert len(cases) == len(graded)
    targets = scoring.truth(cases)
    counts, summary, rows = analyze(meta, graded, cases, targets)
    h = c.rows(W / "margins.jsonl.gz", rows)
    assert list(c.consume(W / "margins.jsonl.gz", h)) == rows
    result = dict(
        bindings={
            str(E / "freeze.json"): pin,
            str(E / "result.json"): grade,
            **c.pins(
                [
                    R / "margins.py",
                    E / "proof.json",
                    E / "margins.md",
                    "research/formal/LinkedPages.lean",
                ]
            ),
        },
        eligibility=counts,
        arms=summary,
        rows=h,
        cost=c.cost(tick),
    )
    print(c.save(dest, result), counts, flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
