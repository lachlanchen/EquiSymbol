"""Paired photo bootstrap for whole answers. No text or image data needed."""

from collections import Counter, defaultdict
from itertools import combinations
import numpy as np

DRAWS = 10000
SEED = 1200469
PRIMARY = ("ink_picture", "answer_picture", "index_picture", "paint_picture")
CONTROL = ("ink_picture", "paint_picture", "ink_typed", "paint_typed", "paint_exchange")


def multiset(rows):
    """Canonical ordering, independent of image names and enumeration order."""
    return [[list(x), n] for x, n in sorted(Counter(map(tuple, rows)).items())]


def vectors(records, langs, *, pair=False, differing=False, subset=False):
    """An image may carry multiple eligible questions and multiple languages."""
    if differing and not pair:
        raise ValueError("A difference needs two questions")
    langs = sorted(langs)
    arms = CONTROL if subset else PRIMARY
    clusters = defaultdict(dict)
    for r in records:
        if subset and not r["control"]:
            continue
        if pair and (not r["pair"] or (differing and not r["different"])):
            continue
        clusters[r["photo"]].setdefault(r["language"], []).append(
            [int(r["answers"][arm]["exact"]) for arm in arms]
        )
    width = 1 + len(arms)
    rows = {lang: [] for lang in langs}
    joint = []
    overlap = 0
    for photo in clusters.values():
        item = []
        for lang in langs:
            if lang not in photo:
                item.extend([0] * width)
                continue
            matrix = photo[lang]
            if pair and len(matrix) != 2:
                raise ValueError("Every selected pair needs two distinct turns")
            if pair:
                vector = [1] + [a * b for a, b in zip(*matrix, strict=True)]
            else:
                vector = [len(matrix)] + [sum(v) for v in zip(*matrix, strict=True)]
            rows[lang].append(vector)
            item.extend(vector)
        if len(photo) > 1:
            overlap += 1
        if set(photo) - rows.keys():
            raise ValueError("Unregistered language")
        joint.append(item)
    return dict(
        arms=list(arms),
        seed=SEED + int(subset),
        language={k: multiset(rows[k]) for k in sorted(rows)},
        shared=overlap,
        joint=multiset(joint) if overlap else None,
    )


def expand(bag):
    values = np.asarray([row for row, _ in bag], dtype=np.int64)
    return np.repeat(values, [n for _, n in bag], axis=0)


def sums(matrix, generator, draws):
    """Bound temporary memory. Preserve the PCG64 integer sequence."""
    n, width = matrix.shape
    out = np.empty((draws, width), dtype=np.int64)
    chunk = max(1, min(512, 2**20 // (n * width)))
    for a in range(0, draws, chunk):
        which = generator.integers(0, n, size=(min(chunk, draws - a), n))
        out[a : a + len(which)] = matrix[which].sum(axis=1)
    return out


def interval(v):
    if len(v) == 0:
        return None
    return np.percentile(v, [2.5, 97.5]).tolist()


def estimates(arms, point, reps):
    return dict(
        values=dict(zip(arms, point.tolist(), strict=True)),
        draws=len(reps),
        comparisons={
            arms[j] + "-" + arms[i]: dict(
                difference=float(point[j] - point[i]),
                ci=interval(reps[:, j] - reps[:, i]),
            )
            for i, j in combinations(range(len(arms)), 2)
        },
    )


def calculate(frame, draws=DRAWS):
    arms = frame["arms"]
    rng = np.random.Generator(np.random.PCG64(frame["seed"]))
    lang, excluded, points, curves = {}, [], [], []
    total = np.zeros(1 + len(arms), dtype=np.int64)
    for k, data in sorted(frame["language"].items()):
        if not data:
            excluded.append(k)
            continue
        units = expand(data)
        count = units.sum(axis=0)
        if np.any(units[:, 0] < 1) or np.any(units[:, 1:] > units[:, :1]):
            raise ValueError("Invalid photo counts")
        sample = sums(units, rng, draws)
        total += count
        points.append(count[1:] / count[0])
        curves.append(sample[:, 1:] / sample[:, :1])
        lang[k] = dict(
            photographs=len(units),
            denominator=int(count[0]),
            hits=dict(zip(arms, count[1:].tolist(), strict=True)),
            **estimates(arms, points[-1], curves[-1]),
        )
    out = dict(
        language=lang,
        absent=excluded,
        denominator=int(total[0]),
        hits=dict(zip(arms, total[1:].tolist(), strict=True)),
        macro=None,
        pooled=None,
        joint=None,
    )
    if not points:
        return out
    point = np.mean(points, axis=0)
    out["macro"] = estimates(arms, point, np.mean(curves, axis=0))
    out["pooled"] = dict(zip(arms, (total[1:] / total[0]).tolist(), strict=True))
    if frame["shared"]:
        # Draw global photographs once. Carry their other languages with them.
        joint = expand(frame["joint"])
        languages = sorted(frame["language"])
        rng = np.random.Generator(np.random.PCG64(frame["seed"]))
        sample = sums(joint, rng, draws).reshape(draws, len(languages), -1)
        target = sample[:, [k in lang for k in languages]]
        target = target[(target[:, :, 0] > 0).all(axis=1)]
        out["joint"] = estimates(
            arms, point, (target[:, :, 1:] / target[:, :, :1]).mean(axis=1)
        )
        check = joint.sum(axis=0).reshape(len(languages), -1).sum(axis=0)
        if not np.array_equal(check, total):
            raise ValueError("Joint and marginal counts differ")
    return out


def panels(records, languages):
    for subset in (False, True):
        for name, pair, differing in [
            ("question", False, False),
            ("pair", True, False),
            ("different", True, True),
        ]:
            key = ("control_" if subset else "") + name
            yield (
                key,
                vectors(
                    records, languages, pair=pair, differing=differing, subset=subset
                ),
            )


def decision(results):
    def positive(panel, contrast):
        record = results[panel]
        if record["absent"] or record["macro"] is None:
            return False
        low, _ = record["macro"]["comparisons"][contrast]["ci"]
        return low > 0

    gates = {
        "answer_over_ink": positive("question", "answer_picture-ink_picture"),
        "paint_over_answer": positive("question", "paint_picture-answer_picture"),
        "paint_over_index": positive("question", "paint_picture-index_picture"),
        "both_over_ink": positive("pair", "paint_picture-ink_picture"),
        "intact_over_exchange": False,
    }
    subset = results["control_question"]
    if not subset["absent"] and subset["macro"] is not None:
        # The stored contrast is donor minus intact.
        key = "paint_exchange-paint_picture"
        gates["intact_over_exchange"] = subset["macro"]["comparisons"][key]["ci"][1] < 0
    return dict(
        answer=gates["answer_over_ink"],
        paint=all(v for k, v in gates.items() if k != "answer_over_ink"),
        checks=gates,
    )
