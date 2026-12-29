"""Independent source correspondence, overlap, exact scores and paired intervals."""

from collections import Counter
from zipfile import ZipFile
import sys
import numpy as np
from research.document_eye import atlas, recount, evidence
from . import study as h, grade as g, write as w
from .study import c, z


def local(page, u, ref, table):
    rows, n, _ = recount.boxes(ref, table, u["size"])
    match = recount.pairing(page["coords"].astype(float), rows)
    seen = np.flatnonzero(match >= 0)
    keys = rows[match[seen], 4]
    foreground = set(seen[rows[match[seen], 5] > 0].tolist())
    take = seen[keys >= 0]
    gold = keys[keys >= 0].astype(int)
    proposals = page["mark"][take, :5].astype(int)
    raw = np.maximum(page["mark"][take, 5:10].astype(float), 1e-12)

    def score(side):
        mass = raw * np.exp(page[side][take].astype(float))
        normalized = (mass / mass.sum(axis=1, keepdims=True)).astype(np.float32)
        return proposals[np.arange(len(take)), np.argmax(normalized, axis=1)]

    a = proposals[:, 0]
    b = score("scores")
    mismatch = score("displaced")
    counts = dict(
        sites=len(match),
        matched=len(seen),
        required=n,
        available=len(foreground),
        labels=len(take),
        first=int(sum(gold == a)),
        near=int(sum(gold == b)),
        wrong=int(sum(gold == mismatch)),
        covered=int(sum((gold[:, None] == proposals).any(axis=1))),
        fixed=int(sum((gold == b) & (a != b))),
        broken=int(sum((gold == a) & (a != b))),
        changed=int(sum(a != b)),
    )
    assert counts["fixed"] - counts["broken"] == counts["near"] - counts["first"]
    return counts, foreground


def validate(rows, release, source, units):
    refs = g.scoring.truth(source, units)
    table, _ = atlas.names()
    actions = (
        "original",
        "original",
        "original",
        "original",
        "revisit",
        "revisit",
        "exchange_q",
        "exchange_p",
    )
    assert w.ARMS == (
        "isolated",
        "page",
        "context",
        "rotated",
        "reread",
        "revisited_isolated",
        "other_q",
        "other_p",
    )
    drift = 0.0
    with ZipFile(h.file(release, w.CROPS)) as f:
        for i, (u, produced, scored) in enumerate(
            zip(units, h.rows(release, w.LEDGER), rows, strict=True)
        ):
            page, sha = evidence.load(f, i)
            assert sha == produced["arrays"] and u["sha"] == scored["source"]
            ref = refs[i]
            body = "".join(ref["answer"])
            assert scored["target"] == c.digest(body)
            assert scored["parts"] == len(ref["answer"]) and scored["length"] == len(
                recount.text(body)
            )
            counts, foreground = local(page, u, ref, table)
            assert counts == scored["optical"]
            for name in w.ACTIONS:
                field = page[name + "_field"]
                selected = produced["delivered"][name]["sites"]
                delta = recount.independent(field, "grid", selected)
                drift = max(drift, delta)
            for key, op in zip(w.ARMS, actions, strict=True):
                ids = produced["delivered"][op]["sites"]
                credit = 0 if op == "exchange_p" else len(set(ids) & foreground)
                numbers = recount.numbers(
                    produced["readings"][key], body, ids, counts["required"], credit
                )
                del numbers["runs"]
                assert numbers == scored["grades"][key]
    return float(drift)


def frequency(n):
    rng = np.random.default_rng(512065)
    counts = np.empty((10000, n), np.int32)
    for i, idx in enumerate(rng.integers(0, n, size=counts.shape)):
        counts[i] = np.bincount(idx, minlength=n)
    return counts


def reductions(result, rows):
    errors = []
    matched = [r["optical"] for r in rows if r["optical"]["labels"] > 0]
    assert result["n"] == len(rows) and result["optical"]["unlabeled"] == len(
        rows
    ) - len(matched)
    amounts = Counter()
    for r in rows:
        amounts.update(r["optical"])
    assert dict(amounts) == result["optical"]["totals"]

    def check(delta, data, weights):
        assert (
            int((delta > 0).sum()) == data["wins"]
            and int((delta < 0).sum()) == data["losses"]
        )
        means = (weights @ delta) / len(delta)
        p = np.quantile(means, [0.025, 0.975])
        errors.extend(
            [
                abs(sum(delta) / len(delta) - data["gain"]),
                abs(p[0] - data["low"]),
                abs(p[1] - data["high"]),
            ]
        )
        return bool(p[0] > 0)

    opt = {
        key: np.array([r[key] / r["labels"] for r in matched])
        for key in ("near", "first", "wrong", "covered")
    }
    weights = frequency(len(matched))
    for key, v in opt.items():
        errors.append(abs(sum(v) / len(v) - result["optical"]["mean"][key]))
    optic = [
        check(opt["near"] - opt[k], result["optical"]["contrast"][k], weights)
        for k in ("first", "wrong")
    ]
    weights = frequency(len(rows))

    def values(k, name):
        return np.array([r["grades"][k][name] for r in rows], dtype=float)

    all_ok = {}
    for k in w.ARMS:
        metrics = result["means"][k]
        assert sum(values(k, "normalized")) == metrics["exact"]
        assert sum(values(k, "literal")) == metrics["literal_count"]
        assert sum(values(k, "sites")) == metrics["cells"]
        for score in ("normalized", "literal", "address", "lcs", "bag"):
            u = values(k, score)
            errors.append(abs(sum(u) / len(u) - metrics[score]))
            for other, items in result["contrast"].get(k, {}).items():
                rule = check(u - values(other, score), items[score], weights)
                if score == "lcs":
                    all_ok[k, other] = rule
    assert len(all_ok) == 8
    assert len(errors) == 3 * 42 + 4 + 40 and max(errors) < 1e-11
    transcribe = (
        all(optic) and all_ok["context", "page"] and all_ok["context", "isolated"]
    )
    reread = all(
        all_ok["reread", key] for key in ("context", "isolated", "other_q", "other_p")
    )
    reread = reread and bool(
        sum(values("reread", "normalized")) >= sum(values("isolated", "normalized"))
    )
    assert result["decision"] == dict(
        recognize=all(optic), transcribe=transcribe, reread=reread
    )
    return float(max(errors))


def main(pin):
    ts, b = h.start(
        "verification",
        h.R / "verification.py",
        h.path("result"),
        z.R / "recount.py",
        *g.contract(),
    )
    score = h.read("result", pin)
    release, source, units = g.inputs(score["seal"])
    rows = list(h.rows(score, g.GRADE))
    objective = validate(rows, release, source, units)
    intervals = reductions(score, rows)
    h.publish(
        "verification",
        ts,
        b,
        result=pin,
        rows=len(rows),
        answers=len(rows) * 8,
        masks=len(rows) * 4,
        intervals=42,
        summary_drift=intervals,
        decision_drift=objective,
        decision=score["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
