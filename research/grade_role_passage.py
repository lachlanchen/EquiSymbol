"""Score only the previously recorded answers and the six verified additions."""

from __future__ import annotations
from collections import defaultdict
import sys
import numpy as np
from research import verify_role_passage as verifier, grade_stream_parallel as earlier
from research.ilm_biography_data import check, pack, unpack, read, write, sha
from research.stream_exam_kit import load_rows

a = verifier.a
GRADE = a.LOCAL / "metrics.gz"
RESULT = a.PUBLIC / "result.json"
NAMES = ("original", *a.NAMES)
SEEDS = {"en": 606316, "zh": 606317}
PRIMARY = ("extra/same/en", "extra/same/zh")


def observations(review, rows, prior):
    address = earlier.labels(review)
    original = load_rows(earlier.GRADES, prior["ledger"])
    for i, (entry, old) in enumerate(zip(a.scored(rows), original, strict=True)):
        r, s, _, p, z, prev, e = entry
        check(all(s[k] == old[k] for k in s), "same source")
        attrs, spans = earlier.entry(s, p, address)
        check(all(0 <= left < u <= len(p) for left, u in spans), "unclipped addresses")
        valid = sorted(set((left, u) for left, u in spans if u - left <= 96))
        check(bool(valid), "nonempty answer set")
        starts, ends = np.array(valid).T
        offset = starts * 96 + (ends - starts - 1)
        keys = np.flatnonzero(np.isfinite(z))
        loc = np.searchsorted(keys, offset)
        check(np.array_equal(keys[loc], offset), "address presence")
        base = z.ravel()[offset, None].astype(np.float64)
        weights = np.column_stack((base, base + e[loc]))
        out = r["answers"]
        high = np.array([out[k]["normalizer"] for k in NAMES])
        cost = (high - np.logaddexp.reduce(weights, axis=0)) / np.log(2.0)
        check(np.isfinite(cost).all() and cost.min() > -1e-9, "log sum")
        pos = [(out[k]["left"], out[k]["right"]) for k in NAMES]
        hits = [site in valid for site in pos]
        ink = [out[k]["sha256"] for k in NAMES]
        last = old["arms"]["more"]
        check(
            [last["exact"], last["pixels"], last["left"], last["right"]] == [hits[0], ink[0], *pos[0]],
            "original score",
        )
        check(attrs["language"] == old["language"] and attrs["article"] == old["article"], "old group")
        sect = s["section"]
        tags = [sect]
        if sect == "extra":
            tags.append(attrs["panel"])
        if sect == "development":
            tags.extend(k for k in ("screened", "article_screened") if attrs["exposure"][k])
        yield dict(
            index=i,
            uid=s["uid"],
            section=sect,
            tags=tags,
            view=s["view"],
            lang=attrs["language"],
            doc=attrs["article"],
            slot=attrs["slot"],
            addresses=valid,
            hits=hits,
            bits=cost.tolist(),
            pos=pos,
            ink=ink,
        )
        if (i + 1) % 1000 == 0:
            print("score", i + 1, flush=True)


def group(x):
    by = x[:, 1::2].mean(axis=1)
    ctrl = x[:, 2::2].mean(axis=1)
    return np.stack((by - x[:, 0], by - ctrl, x[:, 1] - x[:, 0]), axis=-1)


def make_ci(values, docs, seed):
    # A question-weighted ratio over resampled complete source articles.
    groups, n = np.unique(docs, return_inverse=True)
    n = n.ravel()
    size = np.bincount(n)
    sums = np.zeros((len(groups), values.shape[1]))
    np.add.at(sums, n, values)
    index = np.random.Generator(np.random.PCG64(seed))
    rows = []
    for _ in range(100):
        draws = index.integers(len(groups), size=(100, len(groups)))
        w = np.bincount(
            (draws + len(groups) * np.arange(100)[:, None]).ravel(), minlength=len(groups) * 100
        ).reshape(100, -1)
        rows.append((w @ sums) / (w @ size)[:, None])
    ci = np.quantile(np.vstack(rows), (0.025, 0.975), axis=0)
    return [
        dict(delta=float(mean), lower=float(lo), upper=float(hi))
        for mean, lo, hi in zip(values.mean(0), *ci, strict=True)
    ]


def movements(x, v):
    return dict(gains=int(((x == 1) & (v == 0)).sum()), losses=int(((x == 0) & (v == 1)).sum()))


def summary(rows, seed, mixed):
    hit = np.array([x["hits"] for x in rows], int)
    bits = np.array([x["bits"] for x in rows])
    docs = [x["doc"] for x in rows]
    loc = np.array([x["pos"] for x in rows])
    changed = (loc != loc[:, :1]).any(2)
    overlap = np.array([x["ink"] for x in rows])
    columns = [group(hit), group(bits)]
    both = None
    if mixed:
        check(docs[::2] == docs[1::2] and len(set(docs)) * 2 == len(rows), "two questions")
        both = hit[::2] * hit[1::2]
        columns.append(np.repeat(group(both), 2, axis=0))
    intervals = make_ci(np.column_stack(columns), docs, seed)
    comparisons = ("matched_original", "matched_moved", "first_original")
    results = {}
    for j, k in enumerate(NAMES):
        stat = dict(
            hits=int(hit[:, j].sum()),
            mean_bits=float(bits[:, j].mean()),
            changed=int(changed[:, j].sum()),
            ink_changed=int((overlap[:, j] != overlap[:, 0]).sum()),
            against_original=movements(hit[:, j], hit[:, 0]),
        )
        if j % 2:
            stat["against_moved"] = movements(hit[:, j], hit[:, j + 1])
        if mixed:
            stat["both"] = int(both[:, j].sum())
        results[k] = stat
    contrasts = {
        name: dict(zip(comparisons, intervals[3 * i : 3 * (i + 1)], strict=True))
        for i, name in enumerate(("accuracy", "bits", "both")[: len(columns)])
    }

    def matched(x):
        return float(x[:, 1::2].mean())

    def control(x):
        return float(x[:, 2::2].mean())

    return dict(
        n=len(rows),
        articles=len(set(docs)),
        seed=seed,
        arms=results,
        average=dict(
            matched=matched(hit),
            moved=control(hit),
            matched_bits=matched(bits),
            moved_bits=control(bits),
        ),
        **contrasts,
    )


def analyze(records, prior):
    collections = defaultdict(list)
    blank = {}
    originals = []
    for row in records:
        for tag in row["tags"]:
            collections["/".join((tag, row["view"], row["lang"]))].append(row)
        k = row["section"], row["uid"]
        if row["view"] == "erased":
            check(
                len(set(row["ink"])) == 1 and max(row["bits"]) - min(row["bits"]) < 1e-9,
                "no information when erased",
            )
            check(k not in blank, "single erased control")
            blank[k] = row
        elif row["view"] in ("mixed", "same", "original"):
            originals.append(row)
    check(len(originals) == len(blank), "controls")
    erased = defaultdict(list)
    for r in originals:
        b = blank[r["section"], r["uid"]]
        check(b["doc"] == r["doc"] and b["addresses"] == r["addresses"], "paired control")
        erased[r["section"] + "/" + r["lang"]].append((r, b))
    diffs = {}
    for tag, pairs in erased.items():
        diffs[tag] = {
            k: dict(
                changed=sum(x["ink"][j] != b["ink"][j] for x, b in pairs),
                **movements(
                    np.array([x["hits"][j] for x, _ in pairs]),
                    np.array([b["hits"][j] for _, b in pairs]),
                ),
            )
            for j, k in enumerate(NAMES)
        }
    views = {}
    for i, key in enumerate(sorted(collections)):
        seed = SEEDS[key.split("/")[-1]] if key in PRIMARY else 606318 + i
        stat = summary(collections[key], seed, key.startswith("mixed/"))
        ref = prior["views"][key]
        check(
            ref["count"] == stat["n"]
            and ref["articles"] == stat["articles"]
            and ref["arms"]["more"]["hits"] == stat["arms"]["original"]["hits"],
            "original denominator",
        )
        views[key] = stat
    check(set(views) == set(prior["views"]), "complete prior")
    test = all(
        views[t]["accuracy"][k]["lower"] > 0
        for t in PRIMARY
        for k in ("matched_original", "matched_moved")
    )
    first = all(views[t]["accuracy"]["first_original"]["lower"] > 0 for t in PRIMARY)
    retained = views["development/original/zh"]["accuracy"]["first_original"]["lower"] > -0.02
    return dict(
        views=views,
        question_effect=diffs,
        decision=dict(
            primary=test, first=first, retained=retained, eligible=test and first and retained
        ),
    )


def main(pin, checked, prior_pin):
    now = a.optics.begin()
    check(not RESULT.exists() and not GRADE.exists(), "no replacement")
    verifier.complete(pin, checked)
    freeze, review, rows = a.replay(pin)
    check(sha(earlier.RESULT) == prior_pin, "prior baseline")
    prior = read(earlier.RESULT)
    check(prior["freeze"] == freeze["config"]["archive"], "same reader")
    records = list(observations(review, rows, prior))
    scores = analyze(records, prior)
    pack(GRADE, records)
    check(len(list(unpack(GRADE))) == len(rows), "all costs")
    report = dict(
        freeze=pin,
        audit=checked,
        baseline=prior_pin,
        source=sha(__file__),
        scoring=sha(earlier.__file__),
        metrics=sha(GRADE),
        draws=10000,
        names=NAMES,
        **scores,
        cost=a.optics.cost(now, 10800),
    )
    write(RESULT, report)
    print(sha(RESULT), report["decision"])


if __name__ == "__main__":
    main(*sys.argv[1:])
