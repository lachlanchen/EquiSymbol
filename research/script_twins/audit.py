"""Recount the release from raw selections, with independent edit and interval code."""

from collections import defaultdict
import math
import sys
import numpy as np
from rapidfuzz.distance import Levenshtein
from research.open_reading import check, emit as prior, reserve as ro
from . import study as s, emit, grade
from .study import c, old


def percentile(v):
    x = sorted(v)

    def at(k):
        i, j = divmod(k * (len(v) - 1), 1000)
        return float(((1000 - j) * x[i] + j * x[i + 1]) / 1000)

    return [at(25), at(975)]


def sample(summary, records):
    articles = sorted({r["group"] for r in records})
    assert len(articles) == summary["articles"]
    code = {k: i for i, k in enumerate(articles)}
    draws = np.random.Generator(np.random.PCG64(30270205)).integers(
        len(articles), size=(10000, len(articles))
    )

    def resample(quantity, count):
        num = np.zeros(len(articles), dtype=np.int64)
        den = num.copy()
        for i, x in enumerate(records):
            k = code[x["group"]]
            num[k] += quantity[i]
            den[k] += count[i]
        return percentile(num[draws].sum(1) / den[draws].sum(1))

    assert summary["questions"] == len(records)
    hits = {}
    denom = np.ones(len(records), dtype=int)

    def match(a, b):
        assert np.allclose(a, b, rtol=0, atol=1e-13)

    for k, v in summary["arms"].items():
        scored = [r[k] for r in records]
        yy = hits[k] = np.asarray([r[0] for r in scored])
        assert v["exact"] == sum(yy) and v["both"] == sum(yy[::2] & yy[1::2])
        match(v["f1"], np.mean([r[1] for r in scored]))
        match(v["rate"]["ci"], resample(yy, denom))
    out = {}
    for k, v in summary["exact_paired"].items():
        a, b = k.split("_minus_")
        delta = hits[a] - hits[b]
        p = resample(delta, denom)
        match(p, v["ci"])
        assert v["gained"] == sum(delta > 0) and v["lost"] == sum(delta < 0)
        out[k] = p
    ink = np.array([r["change"] for r in records])
    for k, mode in enumerate(("original", "joint")):
        assert summary["errors"][mode]["page"]["edits"] == ink[:, k].sum()
    effect = resample(ink[:, 0] - ink[:, 1], ink[:, 2])
    match(effect, summary["cer_before_minus_after"]["page"]["cer"]["ci"])
    return dict(
        n=len(records),
        exact={k: int(v.sum()) for k, v in hits.items()},
        paired=out,
        cer=effect,
    )


def main(pin):
    t, b = s.begin(
        "audit",
        s.R / "audit.py",
        s.R / "grade.py",
        s.R / "emit.py",
        old.R / "check.py",
        old.R / "reserve.py",
        old.R / "emit.py",
        c.check(s.path("score"), pin),
    )
    result = s.read("score", pin)
    y = s.read("outputs", result["outputs"])
    before = old.read("outputs", y["original"])
    data = {}
    for raw in s.rows(y, emit.LOG):
        k = raw["subject"], raw["pid"], raw["query"], raw["mode"]
        assert k not in data
        data[k] = raw
    assert len(data) == y["expected"]
    for raw in old.rows(before, prior.LOG):
        if raw["arm"] == "print":
            k = raw["lang"], raw["pid"], raw["query"], "original"
            assert k not in data
            data[k] = raw
    used = set()
    catalog = defaultdict(list)
    rows = iter(s.rows(result, grade.DETAIL))
    for name, (source, pages, reader) in emit.arrangements(y["reservation"]).items():
        for p, a in zip(pages, reader.rows(source, ro.REFERENCES), strict=True):
            assert p["pid"] == a["pid"]
            era = a["lang"] if name == "retained" else "tc"
            for i, item in enumerate(a["values"]):
                known = next(rows)
                assert known["query"] == item["id"] and known["era"] == era
                row = dict(group=p["group"])
                edit = []
                for arm in result["estimates"][era]["arms"]:
                    idx = 1 - i if arm == "exchange" else i
                    mode = "joint" if arm == "exchange" else arm
                    key = (era, p["pid"], a["values"][idx]["id"], mode)
                    z = data[key]
                    used.add(key)
                    row[arm] = check.score(z.get("answer", ""), item["gold"], a["lang"])
                    expected = known["arms"][arm]
                    assert z.get("packet") == expected["packet"]
                    assert expected["exact"] == row[arm][0] and math.isclose(
                        expected["f1"], row[arm][1], abs_tol=1e-12
                    )
                for arm in ("original", "joint"):
                    z = data[era, p["pid"], item["id"], arm]["p"]
                    edit.append(
                        Levenshtein.distance(p["passage"], z["text"] if z else "")
                    )
                row["change"] = (*edit, len(p["passage"])) if i == 0 else (0, 0, 0)
                catalog[era].append(row)
    assert used == set(data) and next(rows, None) is None
    stats = {k: sample(result["estimates"][k], v) for k, v in catalog.items()}
    primary = stats["tc"]
    fresh = (
        len(catalog["tc"]) >= 128
        and primary["cer"][0] > 0
        and primary["exact"]["joint"] >= 0.30 * primary["n"]
        and min(
            primary["paired"]["joint_minus_" + m][0] for m in ("original", "exchange")
        )
        > 0
    )
    keep = all(
        stats[lang]["paired"]["joint_minus_original"][0] > -0.03
        for lang in ("en", "zh")
    )
    assert fresh == result["decision"]["optional"]
    assert (fresh and keep) == result["decision"]["eligible_for_browser_default_check"]
    print({k: x["exact"] for k, x in stats.items()}, flush=True)
    s.finish(
        "audit",
        t,
        b,
        score=pin,
        checked=len(data),
        results=stats,
        optional=fresh,
        check_default=fresh and keep,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
