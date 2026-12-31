"""Recount from the four-arm responses, including direct vs arithmetic and all intervals."""

from collections import Counter, defaultdict
from decimal import Decimal
import sys
from zipfile import ZipFile
import numpy as np

from research.retained_answers import worked
from research.reading_quantities import study as base
from . import grade, emit, study as s
from .study import c


def number(v):
    return format((Decimal(v) / 1000000).normalize(), "f")


def inspect(row, arm, ref, mate):
    op, a, b, y = ref["label"]
    out = row.get("parts", {}).get(arm, {}).get("response")
    cmd = out["operation"] if out else ("failed" if row.get("error") else "decline")
    text = out["output"]["text"] if out else None
    expected = {2: "read", 4: "sum", 5: "difference"}[op]
    values = [a] if op == 2 else [b, a]
    correct = text == number(y)
    reason = cmd == expected and Counter(
        p["units"] for p in out["operands"]
    ) == Counter(values)
    return dict(
        hit=int(correct),
        supported=int(correct and reason),
        swapped=int(text == number(mate["label"][-1])),
        packet=out["output"]["packet"] if out else None,
        status=cmd,
    )


def recount(result, packet, refs):
    n = 0
    seen = Counter()
    lookup = defaultdict(dict)
    keep = Counter()
    old = base.read("result", base.read("check", s.CHECK)["result"])
    observed = 0
    for row, z in zip(
        s.rows(packet, emit.LOG), s.rows(result, "outcomes.gz"), strict=True
    ):
        doc, idx, v = row["corpus"], row["i"], row["view"]
        assert (doc, idx, v, row["id"]) == (z["corpus"], z["i"], z["view"], z["id"])
        if doc == "switch":
            assert row["mate"] == (idx ^ 1)
            for arm in s.ALL:
                val = inspect(row, arm, refs[idx], refs[idx ^ 1])
                assert z["fields"][arm] == val and idx not in lookup[v, arm]
                lookup[v, arm][idx] = val
                n += 1
        elif doc == "report":
            val = row.get("parts", {}).get("cloze", {}).get("response")
            summary = result["example"][row["group"] + "-" + v][idx]
            if val:
                assert (
                    summary["packet"] == val["output"]["packet"]
                    and summary["text"] == val["output"]["text"]
                )
                assert summary["exact"] == int(
                    val["output"]["text"] == worked.EXPECTED[idx]
                )
            else:
                assert summary["packet"] is None and summary["exact"] == int(
                    worked.EXPECTED[idx] is None and not row.get("error")
                )
            seen["report"] += 1
            n += 1
        else:
            assert doc in ("en", "zh", "drop")
            keep[doc] += z["fields"]["cloze"]["em"]
            seen[doc] += 1
            n += 1
    for k, r in old["retention"].items():
        assert r["n"] == seen[k] and result["retention"][k] == dict(r, cloze=keep[k])
    assert n == packet["outputs"] and seen["report"] == 42
    patterns = defaultdict(list)
    for j in range(0, len(refs), 2):
        direct = sum(refs[i]["label"][0] == 2 for i in (j, j + 1))
        patterns[("calculation", "mixed", "retrieval")[direct]].append(j)
    rng = np.random.default_rng(s.SEED)
    for name in s.GROUPS:
        pairs = patterns[name]
        sample = rng.choice(len(pairs), (10000, len(pairs)))
        joint = {}
        for (v, arm), table in lookup.items():
            assert len(table) == len(refs)
            scores = result["scores"][v]
            expected = scores["groups"][name][arm]
            ab = np.array([table[j]["hit"] + table[j + 1]["hit"] for j in pairs])
            xy = [(table[j], table[j + 1]) for j in pairs]
            rev = np.array([a["swapped"] + b["swapped"] == 2 for a, b in xy], int)
            cnt = sum(
                a["packet"] == b["packet"] and a["packet"] is not None for a, b in xy
            )
            assert (
                expected["hits"],
                expected["both"],
                expected["stable"],
                expected["reverse"],
            ) == (ab.sum(), (ab == 2).sum(), cnt, rev.sum())
            assert expected["supported"] == sum(
                a["supported"] + b["supported"] for a, b in xy
            )
            assert expected["justified"] == sum(
                a["supported"] * b["supported"] for a, b in xy
            )
            if v == "pictured":
                joint[arm] = (ab == 2).astype(int)
                if arm == "cloze":
                    joint["reverse"] = rev
            elif v == "moved" and arm == "cloze":
                joint["moved"] = (ab == 2).astype(int)
            for kind, stats in scores["questions"].items():
                ids = [
                    r["i"] for r in refs if (r["label"][0] == 2) == (kind == "direct")
                ]
                assert (
                    len(ids) == stats[arm]["n"]
                    and sum(table[i]["hit"] for i in ids) == stats[arm]["hits"]
                )
        for label, ci in result["contrasts"][name].items():
            x = joint["cloze"] - joint[label]
            bounds = np.percentile(x[sample].sum(1) / len(x), (2.5, 97.5))
            assert np.allclose(bounds, ci["ci"], rtol=0, atol=1e-12)
            assert (ci["gains"], ci["losses"]) == ((x > 0).sum(), (x < 0).sum())
            assert abs(x.sum() / x.size - ci["delta"]) < 1e-12
            observed += 1
    assert observed == 15 and len(lookup) == 12
    return dict(outputs=n, intervals=observed, paired=12 * len(refs), retention=887)


def main(pin):
    tick, b = s.begin("check", s.path("result"))
    result = s.read("result", pin)
    packet, course, refs = grade.open_labels(result["freeze"])
    assert (
        result["verified"]
        and course["qualification"]
        and result["decision"]["release"]
        == all(result["decision"]["requirements"].values())
    )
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
    assert fits[0]["plan"]["presented"][:3] == [162549, 68897, 8 * 2510]
    assert fits[0]["visits"][-1] == course["coverage"]["train"]["selected"] * 4
    s.finish("check", tick, b, result=pin, verified=True, images=images, **report)


if __name__ == "__main__":
    main(*sys.argv[1:])
