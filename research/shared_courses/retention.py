"""Paired item-weighted inference after sampling complete source groups."""

from collections import defaultdict
from math import fsum
import numpy as np

from . import study as s

DRAWS = 10000
READ = ("upright_en", "upright_zh")
SUPPORT = ("support_en", "support_zh", "support_external")
CALC = ("number", "work")


def interval(rows):
    """Triples are (family, independent specialist score, common model score)."""
    buckets = defaultdict(list)
    for group, x, y in rows:
        if not 0 <= x <= 1 or not 0 <= y <= 1:
            raise ValueError("Scores must lie between zero and one")
        buckets[group].append(y - x)
    if not buckets:
        raise ValueError("No observations")
    denom = np.asarray([len(x) for x in buckets.values()])
    num = np.asarray([fsum(x) for x in buckets.values()])
    groups = len(denom)
    idx = np.random.Generator(np.random.PCG64(s.SEED)).integers(
        groups, size=(DRAWS, groups)
    )
    dist = num[idx].sum(1) / denom[idx].sum(1)
    low, high = np.percentile(dist, [2.5, 97.5])
    return dict(
        n=len(rows),
        groups=groups,
        independent=fsum(r[1] for r in rows),
        shared=fsum(r[2] for r in rows),
        difference=fsum(num) / len(rows),
        low=float(low),
        high=float(high),
        better=sum(int(y > x) for _, x, y in rows),
        worse=sum(int(y < x) for _, x, y in rows),
    )


def comparison(records):
    sections = defaultdict(list)
    for item in records:
        k = item["key"]
        x, y = item["independent"], item["shared"]
        m = item["metric"]
        sections[k].append((item["group"], x[m], y[m]))
    return {k: interval(v) for k, v in sections.items()}


def decision(outcomes, completion):
    primary = {
        **{k: 0.03 for k in READ},
        **{k + "/negative": 0.03 for k in SUPPORT},
        **{"symbolic/picture/" + k: 0.03 for k in CALC},
        "typeset/picture": 0.02,
    }
    safeguards = [k + "/positive" for k in SUPPORT] + [
        f"{language}/{view}/{response}"
        for language in ("en", "zh")
        for view in ("picture", "typed")
        for response in CALC
    ]
    check = {
        k: dict(
            margin=v,
            point=bool(outcomes[k]["difference"] >= -v),
            interval=bool(outcomes[k]["low"] >= -v),
        )
        for k, v in primary.items()
    }
    loss = {
        k: outcomes[k]["difference"]
        for k in safeguards
        if outcomes[k]["difference"] < -0.05
    }
    complete = completion >= 0.95
    return dict(
        primary=check,
        safeguard_losses=loss,
        completion=completion,
        complete=complete,
        all_points=all(x["point"] for x in check.values()),
        all_intervals=all(x["interval"] for x in check.values()),
        recommend=complete
        and not loss
        and all(x["point"] and x["interval"] for x in check.values()),
    )
