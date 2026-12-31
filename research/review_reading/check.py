"""Direct normalized token scoring and independent group-resampling check."""

from collections import Counter
import sys
import numpy as np

from research.turn_memory.census import norm
from . import study as s, grade
from .study import c


def scores(answers, row, name):
    failure = row["failure"] is not None
    no = not failure and row["original_decline" if name == "original" else "decline"]
    text = "" if failure else (row["choices"][name]["text"] or "").strip()
    f = em = 0
    positive = bool(answers)
    if text and no and not positive:
        f = em = 1
    elif text and not no and positive:
        response = norm(text).split()
        if response:
            counts = Counter(response)
            for truth in answers:
                pieces = norm(truth).split()
                other = Counter(pieces)
                common = sum(min(other[t], v) for t, v in counts.items())
                f = max(f, common * 2 / (len(pieces) + len(response)))
                em = max(em, int(response == pieces))
    return np.asarray(
        [
            positive,
            not positive,
            f,
            em,
            bool(text and no and not positive),
            bool(text and no and positive),
            bool(text and not no and not positive),
            bool(text),
            failure,
            not text and not failure,
        ],
        dtype=float,
    )


def replay(doc):
    rows, pred, src = grade.answers(doc["seal"])
    labels = [s.answers(x) for k in s.DOMAINS for x in s.raw(k, "test", labels=True)]
    records = []
    for x, r, references in zip(rows, s.entries(doc, grade.LEDGER), labels, strict=True):
        assert (
            x["id"] == r["id"]
            and x["i"] == r["i"]
            and r["group"] == x["title"]
            and r["domain"] == x["domain"]
        )
        values = []
        for v, n in grade.ORDER:
            arm, action = grade.bucket(n)
            calls = pred[arm, v, x["i"]]
            values.append(scores(references, calls, action))
        assert np.allclose(values, r["scores"], rtol=0, atol=1e-14)
        assert (
            x["primary"]
            == r["primary"]
            == (not x["overlap"]["train_page"] and not x["overlap"]["development_page"])
        )
        records.append(values)
    assert len(rows) == src["n"] and sum(p["primary"] for p in rows) == src["primary"]
    matrix = np.asarray(records)
    for group, table in doc["summary"].items():
        mask = np.array(
            [
                group == "all"
                or (
                    x[group]
                    if group in ("primary", "unseen_question", "unseen_title")
                    else x["primary"] and x["domain"] == group
                )
                for x in rows
            ]
        )
        assert mask.sum() == table["n"]
        if not mask.any():
            continue
        for (view, name), actual in zip(
            grade.ORDER, matrix[mask].sum(axis=0), strict=True
        ):
            counts = table["cells"][view][name]["counts"]
            assert np.allclose(
                actual, [counts[k] for k in doc["columns"]], rtol=0, atol=1e-9
            )
    return [x for x in rows if x["primary"]], matrix[[x["primary"] for x in rows]]


def changes(matrix):
    def f(name, view="print", answerable=False):
        counts = np.moveaxis(matrix[..., grade.ORDER.index((view, name)), :], -1, 0)
        p = (counts[2] - counts[4]) / counts[0]
        return p if answerable else 0.5 * (p + counts[4] / counts[1])

    out = {
        "adapted_original": f("review") - f("original"),
        "adapted_recalibrated": f("review") - f("joint"),
        "recalibrated": f("joint") - f("original"),
    }
    for key in ("joint", "review"):
        out["prior_overlap" if key == "joint" else "overlap"] = f(
            key + "-overlap", answerable=True
        ) - f(key, answerable=True)
    for k in ("review", "review-overlap"):
        out[k + "_absolute"] = f(k)
        out[k + "_pictures"] = f(k) - f(k, "type")
        out[k + "_displace"] = f(k, answerable=True) - f(k, "other", True)
    return out


def paired(cases, matrix, n, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    bank = {}
    for x, grid in zip(cases, matrix, strict=True):
        strata = bank.setdefault(x["domain"], {})
        g = x["title"]
        if g not in strata:
            strata[g] = np.zeros_like(grid)
        strata[g] += grid
    joint = np.zeros((n, *matrix.shape[1:]))
    for values in bank.values():
        arr = np.stack(list(values.values()))
        indices = rng.integers(len(values), size=(n, len(values)))
        for a in range(0, n, 16):
            joint[a : a + 16] += arr[indices[a : a + 16]].sum(axis=1)
    return changes(joint)


def main(pin):
    t, b = s.begin(
        "check",
        s.ROOT / "check.py",
        s.ROOT / "grade.py",
        c.check(s.path("result"), pin),
        "research/turn_memory/census.py",
    )
    doc = s.read("result", pin)
    rows, matrix = replay(doc)
    ready = (
        len(rows) >= 200
        and len(set(x["title"] for x in rows)) >= 50
        and np.asarray(matrix)[:, 0, :2].sum(axis=0).min() > 0
    )
    assert bool(ready) == doc["decision"]["qualified"]
    drift = 0.0
    if ready:
        direct = changes(matrix.sum(axis=0))
        actual = paired(rows, matrix, 10000, 30270174)
        assert direct.keys() == actual.keys() == doc["estimates"].keys()
        low = {}
        for k, v in doc["estimates"].items():
            interval = np.percentile(actual[k], [2.5, 97.5])
            drift = max(
                drift,
                abs(float(direct[k]) - v["point"]),
                max(abs(interval - v["interval"])),
            )
            low[k] = float(interval[0])
        assert drift < 1e-12
        choice = "review-overlap" if low["overlap"] > 0 else "review"
        pos, _, mass, _, refusals, _, _, ok, _, _ = matrix[
            :, grade.ORDER.index(("print", choice)), :
        ].sum(axis=0)
        accepted = all(
            [
                low["adapted_original"] > 0,
                low["adapted_recalibrated"] > 0,
                low[choice + "_absolute"] > 0.5,
                low[choice + "_displace"] > 0,
                (mass - refusals) / pos > 0.35,
                ok >= 0.95 * len(rows),
            ]
        )
        assert (
            doc["decision"]["choice"] == choice
            and doc["decision"]["release"] == accepted
        )
    s.finish(
        "check",
        t,
        b,
        verified=True,
        result=pin,
        primary=len(rows),
        all_rows=doc["summary"]["all"]["n"],
        cells=doc["summary"]["all"]["n"] * len(grade.ORDER),
        intervals=len(doc["estimates"]),
        drift=float(drift),
    )


if __name__ == "__main__":
    main(sys.argv[1])
