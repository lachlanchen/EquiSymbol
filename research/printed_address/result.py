"""After joint closure, compare the word in the reply with the word in the photograph."""

from collections import defaultdict
import sys
import numpy as np
from research.visual_dialogue import common as c
from research.ink_prediction import assess, edition, study as prior
from research.answer_region import seal as old
from equisymbol.visual_dialogue import print_location as m, answer_region as r
from . import study as s, source, seal

LEDGER = "credit.jsonl.gz"
DRAWS = 10000
FIELDS = ("iou", "hit", "joint", "recall", "area", "centre", "empty")
REGIONS = ("all", "narrow", "below_one_row", "taller")


def joined(pin):
    done = s.read("seal", pin)
    archived, inputs = seal.release(done["emit"])
    if (
        not done["passed"]
        or done["source"] != archived["source"]
        or done["counts"]["requests"] != archived["requests"]
    ):
        raise ValueError("Both views must be verified")
    info = source.roster(done["source"])
    references = list(c.consume(source.path("reference"), info["files"]["reference"]))
    results = [row for part in archived["parts"] for row in seal.content(part)]
    for i, (x, y, z) in enumerate(zip(inputs, references, results, strict=True)):
        if (
            not all(y[t] == v for t, v in x.items())
            or x["ordinal"] != i
            or z["id"] != y["id"]
            or z["rgb"] != y["rgb"]
            or z["ordinal"] != i
        ):
            raise ValueError("Matched input and reference required")
    return references, results


def length(box):
    x, y, u, v = box
    return (u - x) * (v - y)


def area(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )


def evaluate(region, src, exact, other=None):
    box = src["box"] if other is None else other
    left, top, right, end = box
    width, height = src["size"]
    target = length(box)
    if "mask" in region:
        mat = old.unpack(region, tuple(src["grid"]))
        binary = r.expand(mat, src["size"])
        hit = int(binary[top:end, left:right].sum())
        returned = int(binary.sum())
        if returned:
            xp = (np.arange(width) + 0.5) @ binary.sum(0) / returned
            yp = (np.arange(height) + 0.5) @ binary.sum(1) / returned
        else:
            xp = yp = -1.0
    else:
        chosen = region["box"]
        hit = area(chosen, box)
        returned = length(chosen)
        xp, yp = (chosen[0] + chosen[2]) * 0.5, (chosen[1] + chosen[3]) * 0.5
    overlap = hit / (target + returned - hit)
    return dict(
        iou=overlap,
        hit=overlap >= 0.5,
        joint=bool(exact and overlap >= 0.5),
        recall=hit / target,
        area=returned / (width * height),
        centre=bool(left <= xp < right and top <= yp < end),
        empty=returned == 0,
    )


def actual(box, y):
    z = box[2:] - box[:2]
    target = y[2:] - y[:2]
    joint = np.maximum(
        0, np.minimum(box[2:], y[2:]) - np.maximum(box[:2], y[:2])
    ).prod()
    return float(joint / (z.prod() + target.prod() - joint))


def certificate(view, ref, mode):
    hw = ref["grid"]
    raw = np.frombuffer(bytes.fromhex(view["logits"][mode]), "<f4").reshape(-1, 5)
    p, atoms = m.edges(raw, hw)
    # The second median implementation sums integer weights exactly.
    pred = m.exact_median(p, atoms)
    rect = m.enclose(pred, ref["size"])
    if rect != view["maps"][mode]["box"]:
        raise ArithmeticError("Median changed")
    norm = np.tile(ref["size"], 2)
    truth = ref["box"] / norm
    dist = []
    for j in range(4):
        a = atoms[:, j]
        order = np.argsort(a)
        coords = a[order]
        probability = p[order]
        k = np.searchsorted(coords, truth[j])
        cdf = np.insert(np.cumsum(probability), k, probability[:k].sum())
        grid = np.insert(coords, k, truth[j])
        signal = np.arange(len(grid)) >= k
        value = float(np.diff(grid) @ np.square(cdf - signal)[:-1])
        minus = probability @ (
            coords * probability.cumsum() - (probability * coords).cumsum()
        )
        energy = p @ np.abs(a - truth[j]) - minus
        if abs(value - energy) > 1e-10 or abs(pred[j] - truth[j]) > 4 * value + 1e-10:
            raise ArithmeticError("Unverified predictive score")
        dist.append(value)
    scores = np.asarray(dist)
    bound = 4 * ((scores[:2] + scores[2:]) / (truth[2:] - truth[:2])).sum()
    loss = 1 - actual(pred, truth)
    rounded = 1 - area(rect, ref["box"]) / (
        length(rect) + length(ref["box"]) - area(rect, ref["box"])
    )
    if (
        loss > bound + 1e-9
        or rounded
        > bound
        + 2 / (ref["box"][2] - ref["box"][0])
        + 2 / (ref["box"][3] - ref["box"][1])
        + 1e-9
    ):
        raise ArithmeticError("Unverified overlap bound")
    return dict(
        score=float(scores.sum()),
        upper=float(bound),
        nontrivial=bool(bound < 1),
        loss=loss,
        slack=float(bound - loss),
    )


def assess_one(ref, record, scorer):
    g = {}
    for view in s.VIEWS:
        item = record["views"][view]
        result = item["record"]
        score = assess.value(scorer, ref["answers"], result)
        exact = bool(score["usable"] and source.text(result["text"]) == ref["name"])
        regions = {k: evaluate(y, ref, exact) for k, y in item["maps"].items()}
        law = {k: certificate(item, ref, k) for k in m.RULES}
        g[view] = dict(
            credit=score["primary"],
            exact=exact,
            finished=score["usable"],
            spatial=regions,
            diagnostics=law,
        )
    box = ref["box"]
    return dict(
        ordinal=ref["ordinal"],
        image=ref["rgb"],
        narrow=ref["narrow"],
        below_one_row=(box[3] - box[1]) * ref["grid"][0] < ref["size"][1],
        views=g,
    )


def metrics(row):
    data = {}
    for view in s.VIEWS:
        rec = row["views"][view]
        loc = rec["spatial"]
        for k, v in loc.items():
            for x in FIELDS:
                data[f"{view}_{k}_{x}"] = float(v[x])
        for key in ("credit", "exact", "finished"):
            data[view + "_" + key] = float(rec[key])
    return data


def shifts(row):
    score = row["views"]
    d = {}
    for mode in s.MODELS:
        for k in ("hit", "iou", "joint"):
            val = score["intact"]["spatial"][mode][k]
            if mode != "distribution":
                d[k + "_vs_" + mode] = intensity(
                    score, "intact", "distribution", k
                ) - float(val)
            d[mode + "_" + k + "_vs_exchange"] = float(val) - intensity(
                score, "exchanged", mode, k
            )
    return d


def intensity(scores, view, mode, k):
    return float(scores[view]["spatial"][mode][k])


def pairs(refs, items):
    for i, j in source.pairs(refs):
        result = {}
        for k in s.MODELS:
            frozen = [items[t]["views"]["intact"]["maps"][k] for t in (i, j)]
            for v, targets in (("own", (i, j)), ("other", (j, i))):
                both = all(
                    evaluate(a, refs[t], False)["hit"]
                    for a, t in zip(frozen, targets, strict=True)
                )
                result[k + "_" + v] = int(both)
            result[k + "_delta"] = result[k + "_own"] - result[k + "_other"]
        yield result


def summary(questions):
    out = {}
    for mode in s.VIEWS:
        records = [x["views"][mode] for x in questions]
        credit = np.mean([r["credit"] for r in records])
        answer = np.array([r["exact"] for r in records])
        full = sum(int(r["finished"]) for r in records)
        scores = {}
        for k in s.MODELS:
            data = [x["spatial"][k] for x in records]
            hit = np.array([x["hit"] for x in data])
            metrics = {f: float(np.mean([x[f] for x in data])) for f in FIELDS}
            metrics.update(
                found=int(hit.sum()),
                matched=int((answer & hit).sum()),
                region_only=int((hit & ~answer).sum()),
                spelling_only=int((~hit & answer).sum()),
            )
            scores[k] = metrics
        diag = {
            k: {
                field: float(np.mean([x["diagnostics"][k][field] for x in records]))
                for field in records[0]["diagnostics"][k]
            }
            for k in m.RULES
        }
        out[mode] = dict(
            credit=float(credit),
            spelled=int(answer.sum()),
            completed=full,
            scores=scores,
            diagnostics=diag,
        )
    return out


def bootstrap(ids, dicts, draws=DRAWS):
    groups = defaultdict(list)
    for k, d in zip(ids, dicts, strict=True):
        groups[k].append(d)
    if not groups:
        return {}
    n = len(groups)
    keys = list(dicts[0])
    sums = np.array(
        [[sum(d[key] for d in rows) for key in keys] for rows in groups.values()], float
    )
    denom = np.array(list(map(len, groups.values())))
    indices = np.arange(n)
    rng = np.random.default_rng(s.SEED)
    samples = []
    for j in range(0, draws, 64):
        b = min(draws - j, 64)
        choice = rng.choice(indices, size=(b, n))
        counts = np.bincount(
            (choice + np.arange(b)[:, None] * n).ravel(), minlength=b * n
        ).reshape(b, n)
        samples.append((counts @ sums) / (counts @ denom)[:, None])
    lo, hi = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0)
    avg = sums.sum(0) / denom.sum()
    return {
        k: dict(
            delta=float(avg[i]),
            low=float(lo[i]),
            high=float(hi[i]),
            gains=sum(int(t[k] > 0) for t in dicts),
            losses=sum(int(t[k] < 0) for t in dicts),
        )
        for i, k in enumerate(keys)
    }


def member(x, group):
    return (
        group == "all"
        or (group == "taller" and not x["below_one_row"])
        or bool(x.get(group, False))
    )


def describe(rows):
    if not rows:
        return dict(n=0)
    ids = [r["image"] for r in rows]
    return dict(
        n=len(rows),
        photos=len(set(ids)),
        views=summary(rows),
        comparisons=bootstrap(ids, [shifts(r) for r in rows]),
    )


def decision(comp):
    req = [
        "hit_vs_patch",
        "hit_vs_vizwiz",
        "distribution_hit_vs_exchange",
        "joint_vs_patch",
    ]
    passed = {k: comp[k]["low"] > 0 for k in req}
    return dict(
        passed=all(passed.values()),
        tests=passed,
        distribution=comp["hit_vs_absolute"]["low"] > 0,
    )


def main(pin):
    start = s.start("result")
    refs, items = joined(pin)
    bound = s.bind(
        "result",
        s.path("seal"),
        s.path("emit"),
        s.R / "seal.py",
        s.R / "emit.py",
        prior.R / "assess.py",
        prior.R / "edition.py",
        edition.META,
        s.M / "print_location.py",
    )
    scorer = assess.evaluator()
    rows = []
    for i, (ref, row) in enumerate(zip(refs, items, strict=True)):
        rows.append(assess_one(ref, row, scorer))
        if (i + 1) % 256 == 0:
            print("graded", i + 1, flush=True)
    agg = {k: describe([r for r in rows if member(r, k)]) for k in REGIONS}
    count = list(pairs(refs, items))
    paired = bootstrap(list(range(len(count))), count)
    digest = c.rows(s.W / LEDGER, rows)
    s.release(
        "result",
        start,
        bound,
        seal=pin,
        ledger=digest,
        seed=s.SEED,
        draws=DRAWS,
        groups=agg,
        pairs=dict(n=len(count), statistics=paired),
        decision=decision(agg["all"]["comparisons"]),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
