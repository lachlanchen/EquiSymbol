"""Recount from the two publisher formats and actual answered streams."""

from collections import Counter
import sys
import unicodedata
import numpy as np
import pyarrow.parquet as pq
from research.observed_pages import source
from research.reading_confirmation import reserve as prior
from . import study as s, seal
from .study import c


def normal(word):
    x = unicodedata.normalize("NFKC", word or "").casefold()
    return "".join(y for y in x if not y.isspace())


def gold(rows, roster):
    photos = {a["id"]: a for a in rows if not a["screen"]}
    expected = {x["id"]: x for x in c.consume(s.WORK / s.REFERENCES, roster["targets"])}
    pages = {r["id"]: r for r in rows if r["screen"]}
    found = {}
    for n, (file, size, digest) in enumerate(source.members()):
        source.check(file, size, digest)
        table = pq.ParquetFile(file)
        offset = 0
        for batch in table.iter_batches(
            columns=["id", "question", "answers"], use_threads=False, batch_size=256
        ):
            for record in batch.to_pylist():
                k = record["id"]
                if k in photos:
                    p = photos[k]
                    assert (n, offset, p["q"]) == (
                        p["part"],
                        p["offset"],
                        record["question"],
                    )
                    found[p["page"]] = record["answers"] or []
                offset += 1
    for name in prior.NAMES:
        for title, p, qs in prior.first.records(name):
            u = prior.uid(name, p)
            if u not in pages or c.digest(prior.norm(title)) != pages[u]["document"]:
                continue
            rule = expected[u]
            valid = [r for r in qs if r["id"] == rule["ids"][0]]
            assert len(valid) == 1
            spans = prior.first.sites(p, valid[0]["answers"])
            assert sorted(tuple(x) for x in rule["targets"][0]) == sorted(
                tuple(x) for x in spans
            )
            found[pages[u]["page"]] = [p[i:j] for i, j in spans]
    assert set(found) == {r["page"] for r in rows}
    return [{normal(x) for x in found[r["page"]]} - {""} for r in rows]


def uncertainty(groups, cols, tab):
    rand = np.random.Generator(np.random.PCG64(s.SEED))
    result = np.zeros((10000, len(cols)), dtype="i8")
    for name in sorted(set(groups)):
        ix = np.flatnonzero(np.array(groups) == name)
        index = rand.integers(0, len(ix), (10000, len(ix)))
        result += np.where(tab[ix][index] < 2, tab[ix][index], 0).sum(1)
    for j, arm in enumerate(cols):
        present = tab[:, j] < 2
        n = int(present.sum())
        if n:
            yield (
                arm,
                n,
                float(tab[present, j].mean()),
                np.percentile(result[:, j] / n, [2.5, 97.5]),
            )


def main(pin):
    t, b = s.next_stage(
        "check",
        "result",
        pin,
        s.ROOT / "check.py",
        "research/answer_transfer/sources.py",
    )
    report = s.read("result", pin)
    verified = s.read("seal", report["seal"])
    _, rows, _, by = seal.inputs(verified["run"])
    pack = s.read("media", verified["media"])
    roster = s.read("roster", s.read("screen", pack["clean"])["source"])
    valid = gold(rows, roster)
    ledger = list(c.consume(s.WORK / s.GRADE, report["grade"]))
    cols = ["native", "general", "exchanged"]
    mask = np.full((len(rows), len(cols)), 2, dtype="i8")
    types = [x["group"] for x in rows]
    primary = Counter()
    scores = Counter()
    total = 0
    for i, (row, d) in enumerate(zip(rows, ledger, strict=True)):
        assert d["index"] == i and row["group"] == d["group"]
        ix = [j for j, k in enumerate(types) if k == types[i]]
        if len(ix) > 1:
            pos = ix.index(i)
            expected = (pos + 1) % len(ix)
            if row["screen"]:
                same = [j for j in ix if rows[j]["dark_ink"] == row["dark_ink"]]
                if len(same) > 1:
                    expected = ix.index(same[(same.index(i) + 1) % len(same)])
            assert (
                by[i, "exchanged", "switch"]["page"]
                == rows[ix[expected]]["page"]
                != row["page"]
            )
        results = {}
        for a, y in d["arms"].items():
            raw = by[
                (i, "original", a)
                if a in ("native", "general", "switch")
                else (i, a, "switch")
            ]
            r = raw["reply"]
            ok = bool(
                normal(r["text"]) in valid[i]
                and r["answer"]
                and r["stop"] in ("complete", "eos")
            )
            assert ok == y["exact"] and (r["engine"] == "native") == y["native"]
            assert y["returned"] == (r["answer"] or {}).get("sha")
            assert y["decision"] == raw["decision"]
            results[a] = int(ok)
            scores[a] += int(ok)
            total += 1
        primary[d["group"]] += results["switch"]
        for j, arm in enumerate(cols):
            if arm in results:
                mask[i, j] = results["switch"] - results[arm]
    assert total == len(by)
    for a, n in scores.items():
        assert n == report["total"]["arms"][a]["exact"]
    for name, n in primary.items():
        assert n == report["by_collection"][name]["arms"]["switch"]["exact"]
    max_abs = 0
    for arm, n, m, limits in uncertainty(types, cols, mask):
        past = report["paired"][arm]
        assert n == past["n"] and m == past["estimate"]
        max_abs = max(max_abs, float(abs(limits - np.array(past["limits"])).max()))
        assert max_abs < 1e-12
    pictures = sum(not x["screen"] for x in rows)
    english = sum(x["screen"] and x["group"].startswith("en-") for x in rows)
    use = sum(
        r["reply"]["engine"] == "native"
        for (i, v, a), r in by.items()
        if v == "original" and a == "switch"
    )
    decision = (
        english >= 96
        and pictures >= 96
        and 4 * use >= len(rows)
        and all(report["paired"][a]["limits"][0] > 0 for a in cols)
    )
    assert decision == report["transfer"]
    s.end(
        "check",
        t,
        b,
        result=pin,
        exact=scores,
        units=len(rows),
        questions=total,
        native=use,
        transfer=decision,
        interval_drift=max_abs,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
