"""Paired whole-document comparison. An image, both questions and both layouts stay together."""

import numpy as np

from research.context_words import reserve as r
from research.context_words.confirmation import analysis as previous
from research.visual_reading.grade import devices
from research.reading_confirmation.analysis import cost_per_hit as cost_per_hit, rate

SEED = 603190
REPEATS = 10000
NAMES = ("bound", "permuted", "interaction")


def observations(row, names=NAMES):
    common = previous.observations(row, names)
    for reference in names[1:]:
        for v in r.VIEWS:
            for outcome in ("exact", "spelling", "both_criteria"):
                for pair in ("", ":pair"):
                    suffix = f"-{v}:{outcome}{pair}"
                    common["vs-" + reference + "-bound" + suffix] = (
                        common["bound" + suffix] - common[reference + suffix]
                    )
    return common


def summarize(rows, names=NAMES, repeats=REPEATS):
    """The same nonparametric resample supplies every statistic of each collection."""
    scores = {}
    centers = []
    simulations = []
    keys = None
    for index, kind in enumerate(r.NAMES):
        items = [observations(row, names) for row in rows if row["key"] == kind]
        if keys is None:
            keys = list(items[0])
        assert all(list(item) == keys for item in items)
        n = len(items)
        values = np.array([list(x.values()) for x in items], dtype=np.float64)
        rng = np.random.Generator(np.random.PCG64(SEED + index))
        draws = rng.integers(n, size=(repeats, n))
        histogram = np.zeros((repeats, n), np.float64)
        np.add.at(histogram, (np.arange(repeats)[:, None], draws), 1)
        assert np.all(histogram.sum(1) == n)
        sample = histogram @ values / n
        avg = values.mean(0)
        centers.append(avg)
        simulations.append(sample)
        scores[kind] = dict(n=n, rates=rate(keys, avg, sample))
    assert sum(x["n"] for x in scores.values()) == len(rows)
    return dict(
        collections=scores,
        macro=rate(keys, np.mean(centers, axis=0), np.mean(simulations, axis=0)),
        repeats=repeats,
        first_seed=SEED,
    )


def decision(stats, native, reference, generator, meter):
    device = devices(native, generator)
    original = devices(reference, generator)
    matched = bool(device and device == original)
    params = generator["parameters"]["learned"]
    ours = native["models"]["bound"]["inventory"]["total"]
    assert params == 2127532032 and ours == native["models"]["permuted"]["inventory"]["total"]
    macro = stats["macro"]

    def positive(name):
        return macro[name]["interval"][0] > 0

    def minimum(key, ci=False):
        def reducer(c):
            val = c["rates"][key]
            return val["interval"][0] if ci else val["value"]

        return min(map(reducer, stats["collections"].values()))

    views = {}
    for v in r.VIEWS:
        m = "bound-" + v
        g = "qwen-" + v
        a, b = meter[m], meter[g]
        views[v] = dict(
            meaning=positive("vs-permuted-" + m + ":exact:pair"),
            improvement=positive("vs-interaction-" + m + ":exact:pair"),
            sensitivity=positive("sensitivity-" + m + ":exact"),
            generator=positive("sensitivity-" + g + ":exact"),
            worst_location=minimum("vs-interaction-" + m + ":exact"),
            worst_spelling=minimum("vs-interaction-" + m + ":spelling"),
            spelling_floor=minimum("vs-qwen-" + m + ":spelling", True),
            joint_floor=minimum("vs-qwen-" + m + ":both_criteria", True),
            repeatable=all(y["unchanged"] == y["calls"] for y in (a, b)),
            ratio=b["full"]["median_seconds"] / a["full"]["median_seconds"],
            individual_ratio=b["full"]["median_ms"] / a["full"]["median_ms"],
        )
    view = views.values()
    meaning = all(v["meaning"] for v in view)
    useful = meaning and all(
        v["improvement"] and v["sensitivity"] and min(v["worst_location"], v["worst_spelling"]) >= -0.03
        for v in view
    )
    quality = all(v["sensitivity"] and v["generator"] and v["spelling_floor"] >= -0.03 for v in view)
    hundred = matched and quality and all(v["repeatable"] and v["ratio"] >= 100 for v in view)
    small = params >= 100 * ours
    return dict(
        views=views,
        correspondence=meaning,
        recommend=useful,
        device=device,
        reference_device=original,
        same_device=matched,
        comparison_size=params,
        model_size=ours,
        weight_ratio=params / ours,
        under_one_percent=small,
        matched_quality=quality,
        matched_100x_size=quality and small,
        matched_100x_pass=hundred,
        matched_single_100x=hundred and all(v["individual_ratio"] >= 100 for v in view),
    )
