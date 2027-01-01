"""Re-derive outcomes and resampling from the actual final cells, not their scores."""

from collections import Counter
from hashlib import sha256
import sys
from zipfile import ZipFile
import math
import numpy as np
from equisymbol.paired_stream import PairedStrip
from radial.ilm.tokens import lexicon
from research.open_reading.corpus import normalized as norm
from . import study as s, reserve, emit, grade
from .study import c


def credit(value, refs):
    clean = norm(value, "zh")
    expected = {norm(y, "zh") for y in refs}
    if not clean:
        return 0, 0.0
    f = 0.0
    for ref in expected:
        common = sum(min(clean.count(ch), ref.count(ch)) for ch in set(clean))
        f = max(f, 2.0 * common / (len(ref) + len(clean)))
    return int(clean in expected), f


def content(z, k):
    if not k:
        return ""
    blob = z.read(k + ".eqr")
    assert sha256(blob).hexdigest() == k
    return "".join(
        lexicon().known(g) or "\ufffc" for g in PairedStrip.loads(blob).reading.cells
    )


def written(rec):
    return bool(
        rec["packet"]
        and rec["text"].strip()
        and all(v["stop"] == "eos" and not v["empty"] for v in rec["detail"]["parts"])
    )


def recount(z, ref, case, pair):
    assert ref["group"] == case["group"] == pair["group"]
    items = case["outcomes"]
    result = {}
    shared = content(z, items["writing"]["packet"])
    assert shared == items["writing"]["text"]
    coverage = 0
    for j in range(2):
        q = pair["questions"][j]
        can = any(
            norm(t, "zh") and norm(t, "zh") in norm(shared, "zh")
            for t in ref["zh"]["answers"][j]
        )
        assert (
            can == q["coverage"]
            and (can and written(items["writing"])) == q["complete_coverage"]
        )
        coverage += int(can)
    for mode in s.PATHS:
        cells = []
        for i in range(2):
            v = items[mode + str(i)]
            token = content(z, v["packet"])
            assert token == v["text"]
            if mode in ("quote", "english"):
                ok = written(v) and bool(
                    items[mode + "_selection" + str(i)]["text"].strip()
                )
            elif mode == "page":
                ok = bool(token.strip()) and written(items["writing"])
            else:
                ok = bool(token.strip())
            assert ok == v["complete"]
            cells.append(token if ok else "")
        matrix = np.asarray(
            [
                [credit(answer, gold) for answer in cells]
                for gold in ref["zh"]["answers"]
            ]
        )
        assert matrix.shape == (2, 2, 2)
        for j in range(2):
            credited = pair["questions"][j]["replies"][mode]
            assert (
                credited["exact"] == matrix[j, j, 0]
                and credited["switched"]["exact"] == matrix[j, 1 - j, 0]
            )
            assert (
                abs(credited["f1"] - matrix[j, j, 1]) < 1e-14
                and abs(credited["switched"]["f1"] - matrix[j, 1 - j, 1]) < 1e-14
            )
        result[mode] = matrix
    return result, coverage


def verify_arrays(doc, matrices):
    n = doc["articles"]
    assert len(matrices) == n
    draw = np.random.Generator(np.random.PCG64(30270301))
    counts = np.zeros((10000, n))
    for i in range(len(counts)):
        counts[i] = np.bincount(draw.integers(0, n, n), minlength=n)

    def replay(values, tally):
        x = counts @ values / n
        assert abs(math.fsum(values) / n - tally["mean"]) < 1e-13
        return max(abs(np.percentile(x, [2.5, 97.5]) - tally["ci"]))

    diag = {}
    err = []
    changes = {}
    possible = {}
    for label in s.PATHS:
        y = np.stack([q[label] for q in matrices])
        pos = y[:, 0, 0] + y[:, 1, 1]
        neg = y[:, 1, 0] + y[:, 0, 1]
        d = doc["modes"][label]
        for field, arr in (("exact", pos), ("wrong_question", neg)):
            assert arr[:, 0].sum() == d[field]
        assert (
            abs(pos[:, 1].mean() / 2 - d["f1"]) < 1e-14
            and abs(neg[:, 1].mean() / 2 - d["switched_f1"]) < 1e-14
        )
        assert (pos[:, 0] == 2).sum() == d["both"]
        for j, m in enumerate(("exact", "f1")):
            err.append(replay((pos[:, j] - neg[:, j]) / 2, d["over_switch"][m]))
        diag[label] = pos / 2
        changes[label] = dict(
            Counter(str(int(p - v)) for p, v in zip(pos[:, 0], neg[:, 0]))
        )
        if label in ("page", "quote"):
            possible[label] = bool(
                doc["decision"]["writer"]
                and doc["decision"]["reentry"]
                and d["exact"] * 5 >= 2 * n
                and min(d["over_switch"][m]["ci"][0] for m in ("exact", "f1")) > 0
            )
    assert possible == doc["decision"]["eligible"]
    limits = doc["page_minus_quote"]
    for j, m in enumerate(("exact", "f1")):
        err.append(replay(diag["page"][:, j] - diag["quote"][:, j], limits[m]))
    winner = (
        "page"
        if all(o["ci"][0] > 0 for o in limits.values())
        else "quote"
        if all(o["ci"][1] < 0 for o in limits.values())
        else None
    )
    assert winner == doc["decision"]["advantage"] and max(err) < 1e-13
    return dict(intervals=len(err), difference=float(max(err)), changes=changes)


def main(pin):
    t, b = s.begin(
        "audit",
        c.check(s.path("score"), pin),
        s.R / "audit.py",
        s.R / "grade.py",
        *emit.BIND,
    )
    doc = s.read("score", pin)
    evidence = s.read("verification", doc["verification"])
    data = s.read("reservation", doc["reservation"])
    run = s.read("outputs", doc["outputs"])
    assert (
        doc["decision"]["reentry"] == evidence["reentry"]
        and doc["decision"]["writer"] == run["spec"]["eligible"]
    )
    with ZipFile(s.file(run, emit.INK)) as z:
        values = [
            recount(z, *v)
            for v in zip(
                s.rows(data, reserve.REFERENCES),
                s.rows(run, emit.OUTPUT),
                s.rows(doc, grade.SCORES),
                strict=True,
            )
        ]
    assert sum(x[1] for x in values) == doc["coverage"]
    detail = verify_arrays(doc, [x[0] for x in values])
    print(detail["intervals"], detail["difference"], flush=True)
    s.finish(
        "audit",
        t,
        b,
        score=pin,
        outputs=doc["outputs"],
        questions=doc["queries"],
        decision=doc["decision"],
        **detail,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
