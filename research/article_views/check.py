"""Independent matching, scoring and cluster recount from both preserved ledgers."""

from collections import Counter
import sys
import numpy as np

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from research.visual_desk.nhc_panel import clean
from . import study as s, pictures, source, grade
from .study import c


def located(points, rectangles):
    if not points:
        return 0
    data = np.asarray(rectangles, dtype=np.float64)
    x, y = np.asarray(points, dtype=np.float64).T
    x1, y1, x2, y2 = data.T
    extra = (y2 - y1) / 4
    ok = (
        (x[:, None] >= x1 - extra)
        & (x[:, None] <= x2 + extra)
        & (y[:, None] >= y1 - extra)
        & (y[:, None] <= y2 + extra)
    )
    assignment = maximum_bipartite_matching(csr_matrix(ok), perm_type="column")
    return int((assignment >= 0).sum())


def reports(photo, rows):
    by_id = {r["id"]: r for r in rows}
    seen = set()
    gold = grade.keys()
    assert list(by_id) == list(gold)
    for q in s.entries(photo, pictures.LEDGER):
        uid, k = q["id"], q["method"]
        assert (uid, k) not in seen
        seen.add((uid, k))
        r = by_id[uid]
        g = r["answers"][k]
        assert uid.startswith(r["group"] + "-") and uid.startswith(r["stratum"])
        exact = False
        known = False
        quote = False
        correct = False
        if q["folder"] is not None:
            d = c.read(pictures.FOLDER / q["folder"] / "record.json", q["packet"])
            answer = d["strips"]["answer"]
            known = answer["unidentified"] == 0
            if known:
                exact = clean(answer["text"]) == clean(gold[uid]["text"])
            spans = [z for z in d["locations"] if z["kind"] == "quote"]
            quote = len(spans) == 1
            assert g["ink"] == answer["png"] and g["output"] == answer["packet"]
            if quote and k != "Displaced":
                p = spans[0]
                points = []
                from radial.ilm.tokens import lexicon
                from equisymbol.visible_reply import Carrier

                raw = c.check(
                    pictures.FOLDER / q["folder"] / "answer.eqg", answer["packet"]
                ).read_bytes()
                reply = Carrier.receive(lexicon(), raw)
                for (a, b, e, f), char in zip(
                    d["strips"]["page"]["boxes"][p["start"] : p["stop"]],
                    reply.characters,
                    strict=True,
                ):
                    if char is None or char.strip():
                        points.append([(e + a) / 2, (b + f) / 2])
                truth = gold[uid]["boxes"]
                n = located(points, truth)
                assert n == len(g["matched"]) and points == g["positions"]
                correct = bool(
                    points and n / len(points) >= 0.8 and n / len(truth) >= 0.8
                )
        assert (g["exact"], g["known"], g["quote"], g["issue"]) == (
            exact,
            known,
            quote,
            bool(q["folder"]),
        )
        if k != "Displaced":
            assert g["located"] == correct and g["hit"] == (correct and exact)
    assert len(seen) == 330 and len(by_id) == 33 * 2


def mechanism(dev, rows):
    tasks, _ = source.assemble(False)
    orig = [s.entries(dev, f"typed/{k}.gz") for k in s.METHODS]
    n = 0
    for task, row, *out in zip(tasks, rows, *orig, strict=True):
        assert row["id"] == task["key"] and row["group"] == task["article"]
        start = 0
        width = 960 - len(task["question"])
        size = len(task["passage"])
        number = row["views"] - 1
        assert number == (size - width + width - 192) // (width - 191)
        cuts = []
        for k in range(number):
            following = (k + 1) * (size - width) // number
            cuts.append((start + width - 95 + following) // 2)
            start = following
        owner = {sum(a >= c for c in cuts) for a, b in task["sites"]}
        okay = {clean(task["passage"][a:b]) for a, b in task["sites"]}
        assert set(row["owners"]) == owner
        for p in out:
            i, j = p["start"], p["end"]
            h = row["answers"][p["condition"]]
            text = p["strip"]["text"]
            assert (
                h["known"] == (text is not None) and h["output"] == p["strip"]["packet"]
            )
            assert h["hit"] == ((i, j) in task["sites"])
            assert h["exact"] == (text is not None and clean(text) in okay)
            assert h["owner"] == (sum(i >= c for c in cuts) in owner)
            n += 1
    return n


def compare(rows, tables, bootstrap):
    assert (
        len(rows) == tables["n"]
        and len(set(r["group"] for r in rows)) == tables["groups"]
    )
    for arm, measure in tables["methods"].items():
        for field, key in [
            ("exact", "exact"),
            ("known", "known"),
            ("hit", "hit"),
            ("located", "located"),
            ("owner", "owner"),
            ("issued", "issue"),
            ("quoted", "quote"),
        ]:
            if field in measure:
                assert measure[field] == sum(1 for x in rows if x["answers"][arm][key])
        if "both" in measure:
            hits = Counter(x["group"] for x in rows if x["answers"][arm]["hit"])
            assert measure["both"] == sum(v == 2 for v in hits.values())
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    weights = np.zeros((10000, len(rows)), np.int16)
    for z in dict.fromkeys(x["stratum"] for x in rows):
        idx = [i for i, x in enumerate(rows) if x["stratum"] == z]
        labels = list(dict.fromkeys(rows[i]["group"] for i in idx))
        look = [labels.index(rows[i]["group"]) for i in idx]
        n = len(labels)
        which = rng.integers(n, size=(10000, n))
        counts = np.zeros_like(which)
        np.add.at(counts, (np.arange(10000)[:, None], which), 1)
        weights[:, idx] = counts[:, look]
    den = weights.sum(1)
    for key, v in bootstrap.items():
        arm, metric = key.split("_")
        differences = []
        for row in rows:
            rec = row["answers"]
            differences.append(int(rec["Across"][metric]) - int(rec[arm][metric]))
        assert v["gain"] == differences.count(1) and v["loss"] == differences.count(-1)
        assert v["delta"] == sum(differences) / len(rows)
        for n, sign in (("gain", 1), ("loss", -1)):
            first = rows[differences.index(sign)]["id"] if sign in differences else None
            assert first == v["first"][n]
        percent = weights @ np.array(differences, dtype=np.int32) / den
        np.testing.assert_allclose(
            np.percentile(percent, [2.5, 97.5]), v["interval"], rtol=0, atol=1e-14
        )


def main(pin):
    t, b = s.begin(
        "verification", s.path("result"), s.ROOT / "grade.py", s.ROOT / "check.py"
    )
    doc = s.read("result", pin)
    locked = s.read("seal", doc["seal"])
    assert locked["verified"]
    p = list(s.entries(doc, grade.REPORTS))
    d = list(s.entries(doc, grade.PAPERS))
    reports(s.read("pictures", locked["pictures"]), p)
    n = mechanism(s.read("mechanism", locked["mechanism"]), d)
    assert n == locked["typed"]
    compare(p, doc["report"], doc["effects"])
    compare(d, doc["squad"], doc["secondary"])
    for k, tab in doc["basins"].items():
        compare([x for x in p if x["stratum"] == k], tab, {})
    methods = doc["report"]["methods"]
    a = methods["Across"]
    ok = (
        a["hit"] >= max(33, methods["Joint"]["hit"], methods["Inside"]["hit"])
        and a["both"] >= 9
    )
    keep = (
        ok
        and min(
            doc["effects"][k]["interval"][0]
            for k in ("Screenshots_hit", "Displaced_exact")
        )
        > 0
    )
    assert doc["decision"]["offer"] == keep
    assert doc["decision"]["primary"] == (
        doc["effects"]["Inside_hit"]["interval"][0] > 0
    )
    s.finish(
        "verification",
        t,
        b,
        result=pin,
        photos=330,
        typed=n,
        intervals=len(doc["effects"]) + len(doc["secondary"]),
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
