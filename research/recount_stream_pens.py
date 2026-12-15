"""Recount public writer tables and paired uncertainty from frozen individual grades. No fitting."""

from collections import Counter, defaultdict
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path("evidence/stream-v1/page-encoder/writing/whole-ink/")
PRIVATE = Path(".local") / HERE.relative_to("evidence") / "assessment.jsonl.gz"
RESULT = "21f163b92eab81866634deea68409525e61b636fae711b870de0027cbabb88ac"


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        while buf := f.read(1 << 18):
            h.update(buf)
        return h.hexdigest()


def paired(summary, clusters, differences, seed):
    assert len(clusters) == len(differences) == summary["n"]
    groups = {}
    for k, d in zip(clusters, differences):
        groups.setdefault(k, []).append(d)
    m = len(groups)
    assert m == summary["units"]
    rng = np.random.default_rng(seed)
    total = np.array([sum(ds) for ds in groups.values()])
    size = np.array([len(ds) for ds in groups.values()])
    z = []
    for _ in range(100):
        idx = rng.integers(m, size=(100, m))
        z.extend(total[idx].sum(1) / size[idx].sum(1))
    np.testing.assert_allclose(np.percentile(z, [2.5, 97.5]), summary["interval"], rtol=0, atol=1e-12)
    assert abs(sum(differences) / len(differences) - summary["delta"]) < 1e-12
    assert [
        sum(bool(k) for k in query)
        for query in (
            [v > 0 for v in differences],
            [v == 0 for v in differences],
            [v < 0 for v in differences],
        )
    ] == [summary[s] for s in ("positive", "zero", "negative")]


def recount():
    p = HERE / "result.json"
    assert digest(p) == RESULT
    r = json.loads(p.read_bytes())
    assert digest(PRIVATE) == r["ledger"]
    with gzip.open(PRIVATE, "rt") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == 15280 == r["rows"]
    assert r["draws"] == 10_000
    arms = set.union(*(set(x["grades"]) for x in rows))
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["task"], row["tag"])].append(row)
    checks = intervals = 0
    for (t, k), group in grouped.items():
        data = r["tables"][t][k]
        assert data["n"] == len(group)
        for a, pred in data["scores"].items():
            for metric, number in pred.items():
                v = [g["grades"][a].get(metric) for g in group]
                if None in v:
                    assert metric == "both"
                    continue
                candidates = sum(v)
                if metric in {"chrf", "delta", "ended_chrf", "f1", "wrong", "content_f1"}:
                    candidates /= len(group)
                assert abs(number - candidates) < 1e-10, (t, k, a, metric, number, candidates)
                checks += 1
    conditions = {}
    for lang in ("en", "zh", "all"):

        def flt(row):
            return lang == "all" or row["tag"].split("/")[0] == lang

        tr = [v for v in rows if v["task"] == "translate" and flt(v)]
        sources = [(v["tag"].split("/")[1], v["unit"]) for v in tr]
        for name, table in r["translation"].items():
            own = table[lang]
            assert len(tr) == own["n"]
            vectors = {}
            for a in own["means"]:
                g = [v["grades"][a] for v in tr]
                vec = [s["chrf"] if s["eos"] and s["valid"] else 0.0 for s in g]
                assert abs(sum(vec) / len(g) - own["means"][a]) < 1e-12
                vectors[a] = vec
                if a == name:
                    assert sum(bool(s["eos"] and s["valid"]) for s in g) == own["valid_end"]
                    vectors["exchanged"] = [s["wrong"] if s["eos"] and s["valid"] else 0.0 for s in g]
                    assert abs(sum(vectors["exchanged"]) / len(g) - own["exchanged"]) < 1e-12
            for competitor, test in own["paired"].items():
                paired(
                    test, sources, [a - b for a, b in zip(vectors[name], vectors[competitor])], r["seed"]
                )
                intervals += 1
        art = (
            sorted(
                [x for x in rows if x["task"] == "articles" and x["tag"].endswith("/intact") and flt(x)],
                key=lambda x: x["id"],
            )
            if lang == "all"
            else grouped["articles", lang + "/intact"]
        )
        report = r["tables"]["articles"][lang + "/intact"]
        subjects = [x["unit"] for x in art]
        assert len(Counter(subjects)) == 256
        for a, score in report["scores"].items():
            for k in ("pictures", "main"):
                assert sum(v["grades"][a][k] for v in art) == score[k]
        for pair, q in report["changes"].items():
            a, b = pair.split("-")
            paired(
                q["main"],
                subjects,
                [v["grades"][a]["main"] - v["grades"][b]["main"] for v in art],
                r["seed"],
            )
            intervals += 1
        conditions[lang] = len(tr)
    return dict(
        result=RESULT,
        ledger=r["ledger"],
        cases=len(rows),
        arms=sorted(arms),
        groups=len(grouped),
        aggregate_checks=checks,
        paired_intervals=intervals,
        translations=conditions,
        program=digest(Path(__file__)),
    )


if __name__ == "__main__":
    result = recount()
    doc = HERE / "recount.json"
    s = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if doc.exists():
        assert doc.read_text() == s
    else:
        doc.write_text(s)
    print(digest(doc), result["cases"], result["aggregate_checks"], result["paired_intervals"])
