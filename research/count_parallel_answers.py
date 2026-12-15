"""Independent clustered re-count from the answer ledger only. No reader or corpus."""

from collections import defaultdict
from pathlib import Path
import hashlib
import gzip
import json

import numpy as np

ROOT = Path("evidence/stream-v1/page-encoder/glance/parallel/")
MODELS = ("shift", "replay", "more", "together", "pages")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def in_range(margin, record, ci):
    assert np.count_nonzero(margin > 0) == record["gains"]
    assert np.count_nonzero(margin < 0) == record["losses"]
    assert abs(margin.mean() - record["delta"]) < 1e-14
    return float(np.max(abs(np.asarray(record["interval"]) - np.quantile(ci, [0.025, 0.975]))))


def check(rep, articles, y, controls=False):
    # Generate the bootstrap as a multiplicity matrix, then sum raw differences.
    keys = sorted(set(articles))
    index = {v: i for i, v in enumerate(keys)}
    n = len(keys)
    assert (rep["articles"], rep["count"]) == (n, len(y))
    sums = np.zeros((n, len(MODELS) + 1), dtype=np.int64)
    for a, row in zip(articles, y, strict=True):
        sums[index[a], :-1] += row
        sums[index[a], -1] += 1
    gen = np.random.Generator(np.random.PCG64(604127))
    total = []
    for _ in range(100):
        z = gen.integers(0, n, (100, n))
        w = np.bincount((z + n * np.arange(100)[:, None]).ravel(), minlength=100 * n).reshape((100, n))
        total.append(w @ sums)
    total = np.concatenate(total)
    errors = []
    for i, model in enumerate(MODELS):
        if controls:
            errors.append(
                in_range(y[:, i], rep["first_minus_second"][model], total[:, i] / total[:, -1])
            )
        else:
            row = rep["arms"][model]
            assert row["hits"] == int(y[:, i].sum())
            assert abs(row["equal_articles"] - np.mean(sums[:, i] / sums[:, -1])) < 1e-14
            assert abs(row["rate"] - y[:, i].mean()) < 1e-14
    if not controls:
        for term, row in rep["contrasts"].items():
            i, j = [MODELS.index(k) for k in term.split("-")]
            errors.append(in_range(y[:, i] - y[:, j], row, (total[:, i] - total[:, j]) / total[:, -1]))
    return errors


def rows(points):
    return np.asarray([[int(r["arms"][m]["exact"]) for m in MODELS] for r in points], dtype=np.int64)


def main():
    assert __debug__
    src = ROOT / "result.json"
    assert digest(src) == "5ffa6541bc8c08e08393e7d6b8cb01a3d75e830cc8f667c5f7f03b9bc5a536d8"
    obj = json.loads(src.read_bytes())
    f = ROOT / "grades.jsonl.gz"
    assert obj["ledger"] == digest(f)
    groups = defaultdict(list)
    n = 0
    with gzip.open(f) as fi:
        for line in fi:
            r = json.loads(line)
            n += 1
            assert all(
                0 <= v["left"] < v["right"] <= r["sizes"][1] and not (v["collision"] and v["exact"])
                for v in r["arms"].values()
            )
            names = [r["section"]]
            if names[0] == "development":
                names.extend(t for t in ("screened", "article_screened") if r["exposure"][t])
            if names[0] == "extra":
                names.append(r["panel"])
            for t in names:
                groups["/".join([t, r["view"], r["language"]])].append(r)
    assert set(groups) == set(obj["views"]) and n == 6752
    gaps = []
    for tag, v in groups.items():
        d = [r["article"] for r in v]
        y = rows(v)
        record = obj["views"][tag]
        gaps += check(record, d, y)
        if "both" in record:
            assert len(d) == 2 * len(set(d))
            keep = sorted(set(d))
            gaps += check(
                record["both"], keep, np.array([np.min(y[np.array(d) == k], axis=0) for k in keep])
            )
    for tag, rep in obj["pairs"].items():
        section, view, lang = tag.split("/")
        t = {"altered": "reserve/same", "extra": "extra/same", "mixed": "mixed/mixed"}.get(
            section, section + "/original"
        )
        a = groups[t + "/" + lang]
        b = {r["uid"]: r for r in groups[tag]}
        right = [b[r["uid"]] for r in a]
        assert [r["article"] for r in a] == [r["article"] for r in right]
        left = rows(a)
        y = rows(right)
        d = [r["article"] for r in right]
        gaps += check(rep, d, left - y, True)
        gaps += check(rep["both"], d, left * y)
        for i, m in enumerate(MODELS):
            if view == "erased":
                continue

            def site(u):
                return tuple(u["arms"][m][mark] for mark in ("left", "right"))

            same = np.array([site(x) == site(z) for x, z in zip(a, right, strict=True)])
            assert same.sum() == rep["stability"][m]["same"]
            assert (same & ~left[:, i].astype(bool) & ~y[:, i].astype(bool)).sum() == rep["stability"][
                m
            ]["same_wrong"]
    assert max(gaps) < 1e-12
    summary = dict(
        result=digest(src),
        ledger=digest(f),
        counter=digest(Path(__file__)),
        pages=n,
        answers=n * len(MODELS),
        views=len(groups),
        paired_views=len(obj["pairs"]),
        intervals=len(gaps),
        largest_absolute_difference=max(gaps),
    )
    print(summary)
    with (ROOT / "recount.json").open("x") as out:
        print(json.dumps(summary, indent=2), file=out)


if __name__ == "__main__":
    main()
