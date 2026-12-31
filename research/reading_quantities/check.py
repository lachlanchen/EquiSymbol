"""Count successes and check original arithmetic using integer decimal units."""

from collections import Counter
from decimal import Decimal
from itertools import combinations
import sys
from zipfile import ZipFile
import numpy as np
from . import grade, emit, study as s
from .study import c


def verify_output(out, expected):
    if out is None:
        return 0, 0
    kind, a, b, y = expected
    text = format((Decimal(y) / 1000000).normalize(), "f")
    match = int(out["output"]["text"] == text)
    if not match or out["operation"] != ("sum" if kind == 4 else "difference"):
        return match, 0
    x, z = out["operands"]
    assert x["start"] < z["start"]
    values = sorted((x["units"], z["units"]))
    return match, int(values == [a, b])


def labels(values, t):
    k, x, y, z = t
    assert k in [4, 5] and z == (x + y if k == 4 else y - x)
    v = list(range(0, 21000000, 1000000)) + values
    v.extend(100000000 - a for a in values if a <= 100000000)
    equal = 0
    for a, b in combinations(values, 2):
        v.extend((a + b, abs(a - b)))
        if sorted([a, b]) == [x, y]:
            equal += 1
    assert 0 < equal <= v.count(z)
    return [v.count(z), equal]


def recount(evaluation, packet, ref):
    hits = Counter()
    all_obs = Counter()
    store = {}
    compared = 0
    for row, item in zip(
        s.rows(evaluation, "outcomes.gz"), s.rows(packet, emit.LOG), strict=True
    ):
        assert all(item[k] == row[k] for k in ("i", "corpus", "group", "view", "id"))
        key = row["corpus"]
        mode = row["view"]
        for arm in s.ALL:
            answer = item.get("parts", {}).get(arm, {}).get("response")
            all_obs[key, mode, arm] += 1
            if key == "ape":
                y = ref[row["i"]]
                assert labels(y["values"], y["label"]) == y["routes"]
                scores = verify_output(answer, y["label"])
                for name, result in zip(["exact", "supported"], scores, strict=True):
                    assert row["fields"][arm][name] == result
                    hits[mode, arm, name] += result
                    hits[mode, arm, name, row["operator"]] += result
                    store.setdefault((mode, arm, name), []).append(result)
            elif key == "report":
                if answer is not None:
                    assert answer["output"]["packet"] == row["fields"][arm]["packet"]
            else:
                hits[key, arm] += row["fields"][arm]["em"]
            compared += 1
    for name in ("pictured", "moved", "typed"):
        group = evaluation["scores"][name]
        for arm in s.ALL:
            assert group["n"] == all_obs["ape", name, arm]
            for k in ("exact", "supported"):
                assert hits[name, arm, k] == group[arm][k]
                if name == "pictured":
                    for op in ("sum", "difference"):
                        assert (
                            hits[name, arm, k, op] == evaluation["scores"][op][arm][k]
                        )
    for arm in s.ALL:
        for k in ("drop", "en", "zh"):
            assert evaluation["retention"][k][arm] == hits[k, arm]
    n = len(ref)
    samples = np.random.default_rng(s.SEED).choice(n, (10000, n))
    count = 0
    for label, rows in evaluation["contrasts"].items():
        a, b = label.split("-")
        for metric, d in rows.items():
            x = np.array(store["pictured", a, metric])
            y = np.array(
                store["moved", a, metric]
                if b == "moved"
                else store["pictured", b, metric]
            )
            res = x - y
            ci = np.percentile(res[samples].sum(axis=1) / n, [2.5, 97.5])
            assert np.allclose(ci, d["ci"], rtol=0, atol=1e-12)
            assert d["gains"] == int((res == 1).sum()) and d["losses"] == int(
                (res == -1).sum()
            )
            assert abs((x.sum() - y.sum()) / n - d["delta"]) < 1e-12
            count += 1
    assert compared == packet["outputs"] and count == 12
    return dict(
        outputs=compared, intervals=count, checked_validation=n * 9, retention=887 * 3
    )


def main(pin):
    tick, b = s.begin("check", s.path("result"))
    result = s.read("result", pin)
    packet, course, refs = grade.open_labels(result["freeze"])
    assert result["verified"] and len(refs) == len({z["key"] for z in refs})
    assert course["qualified"] == result["decision"]["qualification"]
    if not course["qualified"]:
        assert result["decision"]["qualified_reader"] is None
    report = recount(result, packet, refs)
    with ZipFile(s.file(packet, emit.INK)) as z:
        for k in z.namelist():
            assert c.digest(z.read(k)) == k
        images = len(z.namelist())
    fits = []
    for arm, sha in zip(s.ARMS, packet["weights"], strict=True):
        model = s.read(arm, sha)
        assert model["plan"]["digest"] == c.sha(s.file(model, arm + "-batches.bin"))
        assert model["plan"]["presented"] == model["visits"]
        traces = np.load(s.file(model, arm + "-updates.npy"), allow_pickle=False)
        assert (
            traces.shape == (model["plan"]["batches"], 6) and np.isfinite(traces).all()
        )
        assert model["terminal"] != model["initial"]
        fits.append(model)
    assert (
        fits[0]["initial"] == fits[1]["initial"]
        and fits[0]["terminal"] != fits[1]["terminal"]
    )
    assert fits[0]["plan"] == fits[1]["plan"]
    s.finish("check", tick, b, result=pin, verified=True, images=images, **report)


if __name__ == "__main__":
    main(*sys.argv[1:])
