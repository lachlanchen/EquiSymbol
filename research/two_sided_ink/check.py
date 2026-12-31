"""Separate reconstruction from individual trials and both sides of the comparison."""

from collections import Counter
from itertools import zip_longest
import math
import sys
import numpy as np
from . import emit as p, grade as g, lines, study as s, train
from .study import c


def text_credits(guess, answers, lang):
    if not guess or not guess.strip():
        return False, 0.0

    def strip(x):
        return "".join(a for a in x if not a.isspace())

    def split(x):
        return list(strip(x)) if lang == "zh" else x.split()

    hit = False
    best = 0.0
    pred = split(guess)
    for ref in answers:
        gold = split(ref)
        hit |= strip(ref) == strip(guess)
        best = max(
            best,
            2 * sum((Counter(pred) & Counter(gold)).values()) / (len(pred) + len(gold)),
        )
    return hit, best


def estimates(pairs, summary, diff):
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    tested = 0
    largest = 0
    agg = {}
    for group, n in p.GROUPS.items():
        for mode in p.MODES:
            by_id = {}
            for (key, method, index, view), row in pairs.items():
                if (key, method) != (group, mode):
                    continue
                u, v = row["events"]

                def avg(field):
                    return (u[field] + v[field]) / 2

                credit = [
                    avg("exact"),
                    int(u["exact"] and v["exact"]),
                    avg("f1"),
                    avg("delivered"),
                    avg("readable"),
                    row["edits"] / row["marks"],
                ]
                by_id.setdefault(index, []).append(credit)
            assert len(by_id) == n and all(len(a) == 2 for a in by_id.values())
            values = np.array([by_id[i] for i in sorted(by_id)]).mean(axis=1)
            agg[group, mode] = values
            old = summary[group][mode]["all"]
            assert round(values[:, 0].sum() * 4) == old["hits"]
            assert round(values[:, 1].sum() * 2) == old["pairs"]
            assert round(values[:, 3].sum() * 4) == old["completed"]
    for group, n in p.GROUPS.items():
        if group == "displaced":
            continue
        draws = rng.integers(n, size=(10000, n))
        for label, report in diff[group].items():
            first, last = label.split("-")
            other = agg[last, first] if last == "displaced" else agg[group, last]
            change = agg[group, first] - other
            change[:, -1] *= -1
            for j, name in enumerate(g.NAMES):
                vec = change[:, j]
                lo, hi = np.quantile(vec[draws].mean(axis=1), [0.025, 0.975])
                delta = np.max(np.abs(np.array([vec.mean(), lo, hi]) - report[name]))
                largest = max(float(delta), largest)
                assert delta < 1e-11
                tested += 1
    return tested, largest


def main(pin):
    t, b = s.begin(
        "check",
        c.check(s.path("lines"), pin),
        "research/stream_camera/grade.py",
        "research/paired_type/grade.py",
    )
    stamped = s.read("lines", pin)
    report = s.read("result", stamped["result"])
    closure = s.read("seal", report["seal"])
    read = s.read("read", closure["read"])
    assert all(x["verified"] for x in (stamped, report, closure))
    records = g.sources()
    pairs = {}
    total = 0
    for x, y in zip_longest(s.rows(read, p.LOG), s.rows(report, g.LOG)):
        assert (x["group"], x["method"], x["position"], x["view"], x["id"]) == (
            y["group"],
            y["mode"],
            y["i"],
            y["view"],
            y["id"],
        )
        idx = (y["group"], y["mode"], y["i"], y["view"])
        assert idx not in pairs
        pairs[idx] = y
        docs, targets = records[int(y["group"] in ("story", "displaced"))]
        d = docs[y["i"]]
        assert d["id"] == x["id"]
        for raw, score, spans in zip(
            x["events"], y["events"], targets[d["id"]]["targets"], strict=True
        ):
            assert score["delivered"] == (raw["stop"] == "complete")
            guess = raw["answer"]["text"] if score["delivered"] else None
            hit, f = text_credits(
                guess, [d["passage"][i:j] for i, j in spans], d["key"][:2]
            )
            assert score["exact"] == hit and math.isclose(f, score["f1"], abs_tol=1e-14)
            total += 1
    assert total == 2 * p.SESSIONS
    k, delta = estimates(pairs, report["summary"], report["differences"])
    assert k == len(g.NAMES) * (4 + 4 * len(g.CONTRASTS))
    h = Counter()
    for row in s.rows(stamped, lines.LOG):
        for m in p.MODES:
            assert (
                lines.Levenshtein.distance(row["choices"][m], row["target"])
                == row["edits"][m]
            )
            h[(row["group"], m)] += row["edits"][m]
    for (name, mode), value in h.items():
        assert value == stamped["summary"][name]["all"][mode]["edits"]
    d = s.read("course", read["course"])
    a, batch = train.addresses(d)
    proof = []
    for m in s.NEW:
        fit = s.read(m, read[m])
        assert fit["verified"] and fit["steps"] == len(batch)
        model = s.file(fit, train.model_name(m))
        z = np.load(s.file(fit, m + "-updates.npy"), allow_pickle=False)
        assert z.shape == (len(batch), 5) and np.isfinite(z).all()
        assert int(z[:, 2].sum(dtype=np.float64)) == fit["all"]["targets"]
        proof.append((fit["initial"]["common"], fit["noise"], fit["ending"]))
        assert model.stat().st_size > 0
    assert proof[0] == proof[1]
    assert len(a) == d["windows"] and d["active"] == batch.size
    s.finish(
        "check",
        t,
        b,
        verified=True,
        lines=pin,
        answers=total,
        intervals=k,
        max_drift=delta,
        matched=True,
        selection=report["decision"]["selected"],
        files={},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
