"""Select a single global cutoff on the training-side calibration examples."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
import itertools
import math


def select(samples, *, minimum=Fraction(9, 10)):
    """Each row gives language, score, absence flag and correct location.

    A decision is positive for score >= cutoff. Never divide a tie.
    Optimize the mean over languages of balanced utility. The retention
    constraint applies separately to each language's originally correct
    positive examples. Ties in the objective favor retaining more positive
    successes, then the higher threshold.
    """
    groups = Counter()
    positives = Counter()
    items = []
    if not isinstance(minimum, Fraction) or not 0 <= minimum <= 1:
        raise ValueError("The retention fraction must be between zero and one")
    for language, score, absent, exact in samples:
        if not math.isfinite(score) or (exact and absent):
            raise ValueError("Invalid observation")
        groups[language, bool(absent)] += 1
        if exact:
            positives[language] += 1
        items.append((language, float(score), bool(absent), bool(exact)))
    languages = sorted({k for k, _ in groups})
    if not languages or not all(groups[k, y] for k in languages for y in (False, True)):
        raise ValueError("Need both classes in every language")
    # Work in integer units to avoid order effects across equal scores.
    unit = math.lcm(*groups.values())
    weights = {k: unit // n for k, n in groups.items()}
    value = unit * len(languages)
    best = None
    descending = sorted(items, key=lambda x: -x[1])
    k0 = math.nextafter(descending[0][1], math.inf)
    if (not positives or not minimum) and math.isfinite(k0):
        best = (value, 0, k0)
    used = Counter()
    for threshold, rows in itertools.groupby(descending, key=lambda x: x[1]):
        for lang, _, missing, right in rows:
            if missing:
                value -= weights[lang, True]
            if right:
                value += weights[lang, False]
                used[lang] += 1
        if any(used[k] * minimum.denominator < positives[k] * minimum.numerator for k in languages):
            continue
        point = (value, sum(used.values()), threshold)
        if best is None or point > best:
            best = point
    score, count, cut = best
    retained = Counter(lang for lang, x, _, hit in descending if hit and x >= cut)
    assert count == sum(retained.values())
    return dict(
        threshold=cut,
        utility=score / (2 * unit * len(languages)),
        minimum=[minimum.numerator, minimum.denominator],
        calibration={
            k: dict(
                present=groups[k, False],
                absent=groups[k, True],
                unconditional=positives[k],
                retained=retained[k],
            )
            for k in languages
        },
    )
